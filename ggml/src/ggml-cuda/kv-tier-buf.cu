#include "kv-tier-buf.cuh"
#include "kv-tier-meta-plan.h"
#include "kv-tier-policy.h"
#include "elastic-buf.cuh"
#include "sjkvarn-seal-keep.cuh"
#include "win-vram.h"
#include "ggml-backend-impl.h"
#include "../ggml-sjkvarn.h"
#include "ggml-defaults.h"
#include "q8p.cuh"

#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#    include <dirent.h>
#    include <sys/mman.h>
#elif defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#endif

// Implemented in fattn-sjkvarn-compact.cu (same check as qsa-resident-clock.cu:1549).
bool ggml_cuda_flash_attn_ext_sj_kvarn_compact_direct_sel_skip_rows_mask(
        ggml_backend_cuda_context & ctx, const ggml_tensor * dst);

static bool kv_tier_map_groups_impl(
        ggml_backend_buffer_t buf, uint32_t n_groups, ggml_backend_t owning_be, bool enforce_reserve);

namespace {
struct kv_tier_buffer;
}
static bool kv_tier_check_hard_reserve_for_growth(const kv_tier_buffer * b, size_t delta_bytes);
static int  kv_tier_strips_mode(); // GGML_CUDA_AMP_SJ_TIER

namespace {

constexpr int    KV_TIER_CTL_WORDS       = 16; // 0 epoch, 1 hand, 2 n_miss, 3 active(QSA), 4 assigned, 5 filled_slots, 6..15 counters
constexpr int    KV_TIER_STAGE_CTL_WORDS = 10; // 0 staged_this_resolve, 1 ahead_prefix_len, 2..3 u64 staged_total, 4 demand EMA (1/16 units), 5 demand EMA valid, 6 pf_stage_n, 7 prev_stage_n, 8 cross-layer prefetches not resolved yet, 9 unused
constexpr int    KV_TIER_PF_STAT_WORDS   = 24; // 0 calls, 1 assigned, 2 hits, 3 own_resolves, 4 own_hot_assigns, 5 own_hot_pcie, 6 own_staged_pcie, 7 pf_promote_hits, 8 stage_overflow, 9 probation_hits, 10 probation_promotions, 11 probation_inserts, 12 probation_evictions, 13 pf_from_probation, 14 xlayer_pf_issued, 15 xlayer_pf_hits, 16 xlayer_pf_waste, 17 units staged by the page look-ahead, 18..23 unused
constexpr uint32_t KV_TIER_PF_STAGE_MAX_CAP = 256u;
constexpr int    KV_TIER_SRC_PROBATION   = 2047; // miss_slot[] bits 20..30: 0 host master, 1..2046 stage slot + 1, 2047 probation
constexpr uint32_t KV_TIER_HIT_PROBATION = 3u;   // stage_hit[] of a newly staged unit: copy it from probation, not from the host master
constexpr size_t KV_TIER_HOST_CHUNK      = size_t(64) << 20; // 64 MiB chunked pinned host allocation
constexpr size_t KV_TIER_DEFAULT_PAGE    = size_t(2)  << 20; // 2 MiB VMM granularity
constexpr size_t KV_TIER_OS_PAGE         = 4096;

static inline size_t kv_tier_ahead_layer_words(uint32_t stage_units) {
    // [mirror: stage_units + 1] + [applied: stage_units + 1] + [ctl: 4] padded to 16-int32 (64B) alignment
    if (stage_units == 0) {
        return 0;
    }
    const size_t raw = 2u * (size_t(stage_units) + 1u) + 4u;
    return ((raw + 15u) / 16u) * 16u;
}

static inline size_t kv_tier_ahead_pinned_bytes(size_t n_layers, uint32_t stage_units) {
    if (n_layers <= 1u || stage_units == 0) {
        return 0;
    }
    const size_t bytes = n_layers * kv_tier_ahead_layer_words(stage_units) * sizeof(int32_t);
    return ((bytes + KV_TIER_OS_PAGE - 1u) / KV_TIER_OS_PAGE) * KV_TIER_OS_PAGE;
}

struct kv_tier_type {
    ggml_backend_buffer_type buft{};
    ggml_kv_tier_spec        spec{};
    int                      device   = 0;
    int                      physical = 0;
    size_t                   vmm_page = KV_TIER_DEFAULT_PAGE;
    std::string              name;
    std::atomic<uint32_t>    active_tiered_buffers{0};
};

struct kv_tier_tensor {
    ggml_cuda_tiered_map   map{};
    ggml_cuda_tiered_map * device_map       = nullptr;
    uint32_t             * evac_rec_scratch = nullptr; // persistent device scratch [records] inside meta_pool (zero per-step cudaMalloc!)
    int                    device           = -1;
    size_t                 vmm_off          = 0;  // offset inside buffer's VMM reservation (2 MiB aligned)
    size_t                 nbytes           = 0;  // logical tensor bytes (records * record_stride)
    size_t                 host_off         = 0;  // packed offset inside buffer's pinned host arena
    char                 * vmm_ptr          = nullptr; // device VMM pointer (== tensor->data)
    char                 * host_cpu         = nullptr; // host CPU pointer into pinned arena (Stage 2/3)
    const char           * host_dev         = nullptr; // GPU-mapped pointer into pinned arena (Stage 2/3)
    uint32_t               records          = 0;
    uint32_t               units_per_rec    = 1;
    uint32_t               total_units      = 0;
    uint32_t               head_pages       = 0;  // VMM pages [0, head_pages) kept mapped for hot slot pool
    bool                   use_device_map   = false;
    // Per-record metadata (records * heads * meta_head_bytes), allocated for the records in use only and grown with
    // the record high-water (kv_tier_meta_reserve), not for every record the context could ever hold.
    char                 * meta_rec         = nullptr;
    uint32_t               meta_cap         = 0;  // records covered by meta_rec
    // Host-side Stage 2 evacuation bookkeeping
    std::vector<uint8_t>   host_valid;          // [records] 1 once host_cpu holds authoritative record bytes
    std::vector<uint8_t>   vmm_table_live;      // [records] 1 while in-place device m.table[r] still points into tail VMM
    std::vector<uint8_t>   in_evac_queue;       // [records] 1 while r is queued at or ahead of evac_cursor
    std::vector<uint32_t>  evac_order;          // record indices remaining to copy D2H
    size_t                 evac_cursor      = 0;
    uint32_t               evac_target      = 0; // high-water record count scheduled for D2H
    // R3-H4 + R6-M1: Persistent device-owned logical unit scores + QSA pool-coordinate maps inside meta_pool.
    uint16_t             * logical_unit_imp       = nullptr; // [max(total_units, logical_pool_cap)] populated inside ingest_scores()
    int32_t              * logical_pool_cell      = nullptr; // [logical_pool_cap] QSA pool local_cell (nullptr for LSA)
    uint32_t             * logical_pool_mask      = nullptr; // [logical_pool_cap] QSA active token bitmask (nullptr for LSA)
    uint32_t             * logical_pool_count     = nullptr; // [1] device count of active QSA pools
    uint32_t               logical_pool_cap       = 0;
    uint32_t               logical_score_unit_cells = 4;
    bool                   has_logical_scores     = false;
    bool                   logical_scores_pool_mode = false;
    // R4-H1 + R4-M5 + R4-M6 + R5-B2: Unified zero-copy mapped host ahead buffers (carved from buffer's ahead_host_buf).
    int32_t              * ahead_mirror_host  = nullptr; // [stage_n + 1]
    int32_t              * ahead_applied_host = nullptr; // [stage_n + 1]
    int32_t              * ahead_ctl_host     = nullptr; // [4] [0]=armed, [1]=reset_done, [2]=assign_done, [3]=pad
    uint32_t               reset_launched     = 0;       // R5-B2: exact count of queued stage_reset kernels (armed OR unarmed!)
    uint32_t               assign_launched    = 0;       // R5-B2: exact count of queued assign_clock kernels
    bool                   mirror_valid       = false;
    // Transfer summary (kv_tier_log_transfer_summary): host counters only, no device work
    uint32_t               live_records       = 0;       // records the latest batch needs (ensure_meta)
    int64_t                bypass_calls       = 0;       // attention launches of > 8 rows, which skip CLOCK and the stage
    int64_t                bypass_cold_recs   = 0;       // records those launches read from the host master, one pass each
    bool                   strip_bypass_open  = false;   // counted at dispatch; a strip resolve of the same node takes it back
    // Predictive look-ahead prefetch (GGML_OP_LSA_PREFETCH) per-layer scratch & event state
    int32_t              * j3_desc[GGML_LSA_PREFETCH_SOURCES]{};
    size_t                 j3_desc_cap[GGML_LSA_PREFETCH_SOURCES]{};
    bool                   j3_desc_owned[GGML_LSA_PREFETCH_SOURCES]{};
    float                * j3_units[GGML_LSA_PREFETCH_SOURCES]{};
    size_t                 j3_units_cap[GGML_LSA_PREFETCH_SOURCES]{};
    bool                   j3_units_owned[GGML_LSA_PREFETCH_SOURCES]{};
    bool                   j3_issued[GGML_LSA_PREFETCH_SOURCES]{};
    cudaEvent_t            pf_done_ev         = nullptr;
    bool                   pf_pending         = false;
    const ggml_backend_cuda_context * pf_owner_ctx = nullptr;
    // for ggml_cuda_kv_tier_strips_of
    uint8_t              * want               = nullptr; // [total_units] device memory
    int32_t              * want_flag          = nullptr; // host memory, and where the card sees it
    int32_t              * want_flag_dev      = nullptr;
    uint32_t               want_wait          = 1;       // graphs until the next turn: more and more while strips stay without a slot
    uint32_t               want_left          = 0;
};

struct kv_tier_buffer {
    int                    device               = 0;
    int                    physical             = 0;
    kv_tier_type         * type                 = nullptr;
    ggml_cuda_elastic    * vmm                  = nullptr;
    void                 * vmm_base             = nullptr;
    size_t                 vmm_size             = 0;
    size_t                 vmm_page             = KV_TIER_DEFAULT_PAGE;
    size_t                 hard_reserve_bytes   = 0; // R3-H2/R4-H3: backend-enforced hard VRAM cap floor
    uint8_t                clear_val            = 0;
    uint32_t               stage                = GGML_KV_TIER_STAGE1_FULL_VRAM;
    uint32_t               stage1_mapped_groups = 0;
    uint32_t               stage_units          = 0;
    uint32_t               target_hot_units     = 0;
    bool                   use_device_map       = false;
    bool                   in_place_codec       = false;
    bool                   parked               = false; // Stage 1 pages released, card allocations of the cutover still due
    ggml_kv_tier_cutover_params parked_params{};
    std::vector<uint32_t>  released_recs;                // records per layer copied to host by a release_first cutover
    bool                   repacked_s2_counted  = false; // R4-M7: counted in g_kv_tier_repacked_s2_dev[device]

    // Lazy Stage 2/3 pinned host master (0 bytes in Stage 1)
    char                 * host_cpu             = nullptr;
    const char           * host_dev             = nullptr;
    size_t                 host_bytes           = 0;
    bool                   chunked_pin          = false;
    std::vector<std::pair<char *, size_t>> host_chunks;

    // R4-M6: Single OS-page-aligned mapped pinned host block for all layers' ahead mirrors/applied/ctl.
    int32_t              * ahead_host_buf       = nullptr;
    int32_t              * ahead_host_dev       = nullptr;
    size_t                 ahead_host_bytes     = 0;

    // Mapped pinned host mirror for per-layer prefetch counters [n_layers * 4] (zero-sync get_stats)
    uint64_t             * pf_stats_host        = nullptr;
    uint64_t             * pf_stats_dev         = nullptr;
    size_t                 pf_stats_host_bytes  = 0;

    // Lazy Stage 2/3 single coalesced GPU metadata pool + shared staging buffer (0 bytes in Stage 1)
    char                 * meta_pool            = nullptr;
    size_t                 meta_pool_bytes      = 0;
    char                 * stage_buf            = nullptr;
    char                 * stage_buf2           = nullptr;
    size_t                 stage_buf_bytes      = 0;
    char                 * prob_buf             = nullptr; // probation rings of all layers (data + index)
    size_t                 prob_buf_bytes       = 0;
    uint32_t               prob_units           = 0;       // probation slots per layer

    // Low-priority non-blocking D2H evacuation stream, async staging stream, & predictive prefetch stream
    cudaStream_t           copy_stream          = nullptr;
    cudaStream_t           stage_stream         = nullptr;
    cudaStream_t           pf_stream            = nullptr;
    cudaEvent_t            prep_ready_ev        = nullptr;
    cudaEvent_t            stage_done_ev        = nullptr;
    cudaEvent_t            pf_fork_ev           = nullptr;
    // R4-B1: Protect pending staging/ahead ownership per buffer and scope strictly to owning CUDA context!
    std::mutex             stage_mtx;
    std::mutex             pf_mtx;
    bool                   stage_pending        = false;
    bool                   pf_ever_issued       = false;
    const ggml_backend_cuda_context * stage_owner_ctx = nullptr;
    int32_t                ahead_layer          = -1;
    const ggml_backend_cuda_context * ahead_owner_ctx = nullptr;

    size_t                 evac_done_bytes      = 0;
    size_t                 evac_total_bytes     = 0;

    uint8_t              * want_buf             = nullptr;
    int32_t              * want_flags           = nullptr;
    const ggml_backend_cuda_context * want_ctx  = nullptr; // whose graphs read the strips by ggml_cuda_kv_tier_strips_of

    // DMA bytes of the chunked copy helpers, and repacked units staged ahead (a kernel reads those over PCIe, no DMA)
    mutable std::atomic<uint64_t> h2d_dma_bytes{0};
    mutable std::atomic<uint64_t> d2h_dma_bytes{0};
    uint64_t               ahead_repacked_units = 0;

    std::vector<std::unique_ptr<kv_tier_tensor>> tensors;
};

static std::mutex g_kv_tier_buffers_mutex;
static std::vector<kv_tier_buffer *> g_kv_tier_buffers;

// R4-H3: Thread-local snapshot of armed first_ranges so kv_tier_buft_alloc validates initial boot VMM pages
// against hard_reserve_bytes BEFORE calling ggml_cuda_elastic_create()!
// H1: t_kv_tier_defer_boot_map (armed by n == -2, cleared by n == -1) persists across every simple buffer
// inside a Meta multi-card allocation so each card reserves virtual space with 0 physical boot pages.
static thread_local bool                t_kv_tier_first_set      = false;
static thread_local bool                t_kv_tier_defer_boot_map = false;
static thread_local std::vector<size_t> t_kv_tier_first_off;
static thread_local std::vector<size_t> t_kv_tier_first_len;

// R4-M7: Per-device count of repacked buffers currently in transient Stage 2 D2H drain.
static std::atomic<uint32_t> g_kv_tier_repacked_s2_dev[GGML_CUDA_MAX_DEVICES];

// R4-M5 + R4-B1: Context-scoped chunked CUDA graph replay state for tiered ahead staging.
struct kv_tier_replay_node {
    int              index = -1;
    kv_tier_buffer * buf   = nullptr;
    kv_tier_tensor * e     = nullptr;
};
struct kv_tier_replay_state {
    std::vector<kv_tier_replay_node> nodes;
    bool ok = false;
};
static std::mutex g_kv_tier_replay_mutex;
static std::unordered_map<const ggml_backend_cuda_context *, kv_tier_replay_state> g_kv_tier_replay_map;

struct kv_tier_score_binding {
    const ggml_tensor * body             = nullptr;
    uint32_t            score_unit_cells = 16;
    uint32_t            sink_cells       = 0;
    bool                paged            = false;
    // R6-M1: Optional QSA pool_idxs coordinate mapping for multi-user concatenated score tensors.
    const ggml_tensor * pool_idxs        = nullptr;
    const ggml_tensor * pool_idxs_node   = nullptr;
    int                 pool_idxs_src    = -1;
    uint32_t            n_kv_sentinel    = 0;
};

// R6-B1: Exact per-(graph, chunk_idx) captured launch counts for reset_launched / assign_launched!
struct kv_tier_cap_entry {
    kv_tier_tensor * e       = nullptr;
    uint32_t         resets  = 0;
    uint32_t         assigns = 0;
    int32_t          bypass  = 0; // > 8-row launches (kv_tier_count_bypass)
};
struct kv_tier_graph_chunk_key {
    const void * graph_ptr = nullptr;
    size_t       chunk_idx = 0;
    bool operator==(const kv_tier_graph_chunk_key & o) const {
        return graph_ptr == o.graph_ptr && chunk_idx == o.chunk_idx;
    }
};
struct kv_tier_graph_chunk_key_hash {
    size_t operator()(const kv_tier_graph_chunk_key & k) const {
        return std::hash<const void *>{}(k.graph_ptr) ^ (std::hash<size_t>{}(k.chunk_idx) * 0x9e3779b97f4a7c15ULL);
    }
};
struct kv_tier_exec_record {
    const ggml_backend_cuda_context * owner_ctx = nullptr;
    std::vector<kv_tier_cap_entry>    entries;
};
static std::mutex g_kv_tier_cap_mutex;
static std::unordered_map<const ggml_backend_cuda_context *, std::vector<kv_tier_cap_entry>> g_kv_tier_capturing;
static std::unordered_map<kv_tier_graph_chunk_key, kv_tier_exec_record, kv_tier_graph_chunk_key_hash> g_kv_tier_exec_counts;

static void kv_tier_record_launch(
        const ggml_backend_cuda_context & ctx, cudaStreamCaptureStatus cap,
        kv_tier_tensor * e, bool has_reset, bool has_assign) {
    if (!e || (!has_reset && !has_assign)) {
        return;
    }
    if (cap == cudaStreamCaptureStatusNone) {
        if (has_reset)  { ++e->reset_launched; }
        if (has_assign) { ++e->assign_launched; }
        return;
    }
    std::lock_guard<std::mutex> lock(g_kv_tier_cap_mutex);
    auto & vec = g_kv_tier_capturing[&ctx];
    for (auto & ce : vec) {
        if (ce.e == e) {
            if (has_reset)  { ++ce.resets; }
            if (has_assign) { ++ce.assigns; }
            return;
        }
    }
    vec.push_back({ e, has_reset ? 1u : 0u, has_assign ? 1u : 0u });
}

static void kv_tier_count_bypass(kv_tier_tensor * e, int32_t n) {
    const auto & m = e->map.base;
    const uint32_t live = e->live_records > 0 ? e->live_records : e->evac_target;
    uint32_t cold = 0;
    if (e->map.stage == GGML_KV_TIER_STAGE3_HYBRID) {
        // record pages still read their resident slots; the wide strip and QSA readers take the whole body from the host master
        cold = m.cells == m.group ? live - std::min(live, m.slots) : live;
    }
    e->bypass_calls     += n;
    e->bypass_cold_recs += int64_t(n) * cold;
}

// n = 1 counts a > 8-row launch, n = -1 takes it back. Under capture the count is kept with the graph, so replays count too.
static void kv_tier_record_bypass(
        const ggml_backend_cuda_context & ctx, cudaStreamCaptureStatus cap, kv_tier_tensor * e, int32_t n) {
    if (cap == cudaStreamCaptureStatusNone) {
        kv_tier_count_bypass(e, n);
        return;
    }
    std::lock_guard<std::mutex> lock(g_kv_tier_cap_mutex);
    auto & vec = g_kv_tier_capturing[&ctx];
    for (auto & ce : vec) {
        if (ce.e == e) {
            ce.bypass += n;
            return;
        }
    }
    vec.push_back({ e, 0u, 0u, n });
}

static std::atomic<uint64_t> g_kv_tier_gen{0};
static std::atomic<uint64_t> g_kv_tier_pf_gen{0};
static std::atomic<uint32_t> g_kv_tier_active_buffers{0};
static std::atomic<uint32_t> g_kv_tier_score_sink_count{0};

static std::mutex g_kv_tier_graph_mutex;
static std::unordered_map<const void *, uint64_t> g_kv_tier_graph_stamps;

static std::mutex g_kv_tier_score_mutex;
static std::unordered_map<const ggml_tensor *, kv_tier_score_binding> g_kv_tier_score_map;

static inline size_t align_up(size_t v, size_t a) {
    return a ? ((v + a - 1) / a) * a : v;
}

static inline bool is_inplace_spec(const ggml_kv_tier_spec & s) {
    return s.unit_cells == s.record_cells &&
           s.meta_head_bytes == 0 &&
           size_t(s.heads_local) * s.unit_head_bytes == s.record_stride;
}

static const char * kv_tier_buft_name(ggml_backend_buffer_type_t buft) {
    return static_cast<kv_tier_type *>(buft->context)->name.c_str();
}

static kv_tier_tensor * kv_tier_entry(const ggml_tensor * tensor) {
    if (!tensor) {
        return nullptr;
    }
    while (tensor->view_src) {
        tensor = tensor->view_src;
    }
    if (!tensor->buffer || !ggml_cuda_kv_tier_is_buft(tensor->buffer->buft)) {
        return nullptr;
    }
    return static_cast<kv_tier_tensor *>(tensor->extra);
}

static void kv_tier_sync_backend_cb(void * user) {
    if (user != nullptr) {
        ggml_backend_synchronize(static_cast<ggml_backend_t>(user));
    }
}

static void kv_tier_sync_owner(kv_tier_buffer * b, ggml_backend_t owning_be) {
    if (owning_be != nullptr) {
        ggml_backend_synchronize(owning_be);
    } else {
        ggml_cuda_set_device(b->device);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
}

// ============================================================================
// Device Helpers: Atomic EMA, Copy (All 4 Codecs, Alignment-Safe)
// ============================================================================

static __device__ __forceinline__ void kv_tier_atomic_ema_imp(
        uint32_t * imp_slot, uint16_t score_q) {
    if (!imp_slot) {
        return;
    }
    uint32_t old = *imp_slot;
    for (;;) {
        const uint32_t nxt = (score_q > 0u)
                ? ((3u * old + uint32_t(score_q)) >> 2)
                : min(65535u, old + 1024u);
        const uint32_t prev = atomicCAS(imp_slot, old, nxt);
        if (prev == old) {
            break;
        }
        old = prev;
    }
}

static __device__ __forceinline__ void kv_tier_copy_bytes_aligned(
        char * dst, const char * src, size_t nbytes) {
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u;
    if (aligned16) {
        const size_t n_u4 = nbytes / 16;
        for (size_t q = threadIdx.x; q < n_u4; q += blockDim.x) {
            reinterpret_cast<uint4 *>(dst)[q] = reinterpret_cast<const uint4 *>(src)[q];
        }
        for (size_t b = n_u4 * 16 + threadIdx.x; b < nbytes; b += blockDim.x) {
            dst[b] = src[b];
        }
    } else if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 3u) == 0u) {
        const size_t n_u32 = nbytes / 4;
        for (size_t q = threadIdx.x; q < n_u32; q += blockDim.x) {
            reinterpret_cast<uint32_t *>(dst)[q] = reinterpret_cast<const uint32_t *>(src)[q];
        }
        for (size_t b = n_u32 * 4 + threadIdx.x; b < nbytes; b += blockDim.x) {
            dst[b] = src[b];
        }
    } else {
        for (size_t b = threadIdx.x; b < nbytes; b += blockDim.x) {
            dst[b] = src[b];
        }
    }
}

static __device__ void kv_tier_copy_unit_impl(
        const ggml_cuda_tiered_map & tm, int unit, char * dst_base, int dst_idx, int head) {
    const auto & m = tm.base;
    const uint32_t units_per_rec = m.group / m.cells;
    const int record = unit / int(units_per_rec);
    const int sub    = unit % int(units_per_rec);
    const size_t head_rec_bytes = m.stride / m.heads;
    const char * src = m.host + size_t(record) * m.stride + size_t(head) * head_rec_bytes;

    if (m.cells == GGML_QSA_PAGE_CELLS && tm.meta_head_bytes == GGML_QSA_META_HEAD_BYTES) {
        // QSA 4-cell scalar 4/4 page (1,048 bytes/head)
        const int first = sub * 4;
        char * dst = dst_base + (size_t(dst_idx) * m.heads + head) * GGML_QSA_PAGE_HEAD_BYTES;
        for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
            const bool is_v  = i >= 512;
            const int  j     = i % 512;
            const int  token = first + j / 128;
            const int  d     = 2 * (j % 128);
            const uint32_t b0 = ggml_sj_kvarn::code_bit(token, d,     is_v, 256, 128, 4);
            const uint32_t b1 = ggml_sj_kvarn::code_bit(token, d + 1, is_v, 256, 128, 4);
            const auto * payload = reinterpret_cast<const uint32_t *>(src + (is_v ? 16384 : 0));
            dst[i] = ((payload[b0 / 32] >> (b0 % 32)) & 15) |
                    (((payload[b1 / 32] >> (b1 % 32)) & 15) << 4);
        }
        for (int i = threadIdx.x; i < 12; i += blockDim.x) {
            const int offset = i < 4 ? 33792 : i < 8 ? 34560 : 34816;
            reinterpret_cast<uint16_t *>(dst + 1024)[i] =
                reinterpret_cast<const uint16_t *>(src + offset)[first + i % 4];
        }
    } else if (m.cells == GGML_LSA_STRIP_CELLS && tm.meta_head_bytes == GGML_QSA_META_HEAD_BYTES) {
        // LSA 16-cell scalar 4/4 strip (4,192 bytes/head)
        constexpr int D = 256, G = 128, STRIP = 2048;
        constexpr int v_payload = D * 4 / 8 * G;
        constexpr int k_tok     = v_payload + D * 4 / 8 * G + 4 * D;
        constexpr int v_scale   = k_tok + 2 * G + 2 * D;
        constexpr int v_zero    = v_scale + 2 * G;
        char * dst = dst_base + (size_t(dst_idx) * m.heads + head) * GGML_LSA_STRIP_HEAD_BYTES;
        for (int q = threadIdx.x; q < GGML_LSA_STRIP_HEAD_BYTES / 16; q += blockDim.x) {
            const char * s;
            if (q < STRIP / 16) {
                s = src + sub * STRIP + 16 * q;
            } else if (q < 2 * STRIP / 16) {
                s = src + v_payload + sub * STRIP + 16 * (q - STRIP / 16);
            } else {
                const int i = q - 2 * STRIP / 16;
                s = src + (i < 2 ? k_tok : i < 4 ? v_scale : v_zero) + sub * 32 + 16 * (i & 1);
            }
            reinterpret_cast<uint4 *>(dst)[q] = *reinterpret_cast<const uint4 *>(s);
        }
    } else if (m.cells == m.group) {
        // Whole 128-cell record (LSA low-bit 3/3t, 3/2t, etc.)
        char * dst = dst_base + size_t(dst_idx) * m.stride + size_t(head) * head_rec_bytes;
        kv_tier_copy_bytes_aligned(dst, src, head_rec_bytes);
    } else {
        // Generic / plain block KV (contiguous unit_head_bytes per (unit, head))
        const size_t ub = tm.unit_head_bytes;
        const char * s  = src + size_t(sub) * ub;
        char       * d  = dst_base + (size_t(dst_idx) * m.heads + head) * ub;
        kv_tier_copy_bytes_aligned(d, s, ub);
    }
}

// VRAM -> VRAM copy of one (unit, head) between two slots of the hot pool, the stage or the probation ring (all three share one slot layout).
static __device__ void kv_tier_copy_slot_impl(
        const ggml_cuda_tiered_map & tm, const char * src_base, int src_idx, char * dst_base, int dst_idx, int head) {
    const auto & m = tm.base;
    size_t copy_bytes = tm.unit_head_bytes;
    if (m.cells == GGML_QSA_PAGE_CELLS && tm.meta_head_bytes == GGML_QSA_META_HEAD_BYTES) {
        copy_bytes = GGML_QSA_PAGE_HEAD_BYTES;
    } else if (m.cells == GGML_LSA_STRIP_CELLS && tm.meta_head_bytes == GGML_QSA_META_HEAD_BYTES) {
        copy_bytes = GGML_LSA_STRIP_HEAD_BYTES;
    } else if (m.cells == m.group) {
        copy_bytes = m.stride / m.heads;
    }
    const char * src = src_base + (size_t(src_idx) * m.heads + head) * copy_bytes;
    char       * dst = dst_base + (size_t(dst_idx) * m.heads + head) * copy_bytes;
    kv_tier_copy_bytes_aligned(dst, src, copy_bytes);
}

static __device__ __forceinline__ int kv_tier_probation_find_unit(const ggml_cuda_tiered_map & tm, int unit) {
    if (tm.prob.n == 0u || tm.rec_gen == nullptr) {
        return -1;
    }
    return ggml_kv_tier_probation_find(tm.prob, unit, tm.rec_gen[uint32_t(unit) / (tm.base.group / tm.base.cells)]);
}

// Copy one (unit, head) for a prefetch: from probation when it still holds the unit, else from the host master. No resolve of the layer may run at the same time.
static __device__ void kv_tier_copy_unit_ahead_impl(
        const ggml_cuda_tiered_map & tm, int unit, char * dst_base, int dst_idx, int head) {
    const int p = kv_tier_probation_find_unit(tm, unit);
    if (p >= 0) {
        kv_tier_copy_slot_impl(tm, tm.prob.data, p, dst_base, dst_idx, head);
    } else {
        kv_tier_copy_unit_impl(tm, unit, dst_base, dst_idx, head);
    }
}

// ============================================================================
// Device Kernels: Meta Fill, Refresh, Importance Ingest, Enhanced CLOCK + Stage
// ============================================================================

static __global__ void kv_tier_fill_meta_kernel(const ggml_cuda_tiered_map * d_tm, int first_record, int end_record) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const int record = first_record + int(blockIdx.x);
    if (record >= end_record || record >= int(tm.base.records) || !tm.base.meta) {
        return;
    }
    const int head = int(blockIdx.y);
    const char * src  = tm.base.host + size_t(record) * tm.base.stride + size_t(head) * (tm.base.stride / tm.base.heads);
    char       * meta = tm.base.meta + (size_t(record) * tm.base.heads + head) * GGML_QSA_META_HEAD_BYTES;
    for (int i = threadIdx.x; i < 384; i += blockDim.x) {
        reinterpret_cast<uint32_t *>(meta)[i] =
            reinterpret_cast<const uint32_t *>(src + (i < 256 ? 32768 : 33024))[i];
    }
}

// Stage 2 repacked codec dirty tracker: marks any physical record resealed into VMM during Stage 2
// so step_cutover() re-evacuates it before Stage 3 commits (fixes B4 stale host copy).
static __global__ void kv_tier_mark_dirty_vmm_kernel(
        const ggml_cuda_tiered_map * d_tm, const int32_t * desc, int first_record, int end_record) {
    const ggml_cuda_tiered_map tm = *d_tm;
    if (!tm.evac_dirty) {
        return;
    }
    int record = first_record + int(blockIdx.x * blockDim.x + threadIdx.x);
    if (desc) {
        const int S = desc[GGML_SJKVARN_DESC_S];
        const int G = desc[GGML_SJKVARN_DESC_G];
        const int g = (desc[GGML_SJKVARN_DESC_B_OLD] - S) / G + int(blockIdx.x * blockDim.x + threadIdx.x);
        if (g >= (desc[GGML_SJKVARN_DESC_B] - S) / G) {
            return;
        }
        record = desc[GGML_SJKVARN_DESC_TABLE] ? desc[GGML_SJKVARN_DESC_N_ENTRIES + g] : g;
    } else if (record >= end_record) {
        return;
    }
    if (record >= 0 && uint32_t(record) < tm.base.records) {
        tm.evac_dirty[record] = 1u;
        if (tm.rec_gen != nullptr) {
            atomicAdd(tm.rec_gen + record, 1u);
        }
    }
}

static __global__ void kv_tier_refresh_kernel(
        const ggml_cuda_tiered_map * d_tm, const int32_t * desc, int first_record, int end_record) {
    const ggml_cuda_tiered_map tm = *d_tm;
    int record = first_record + int(blockIdx.x);
    if (desc) {
        const int S = desc[GGML_SJKVARN_DESC_S];
        const int G = desc[GGML_SJKVARN_DESC_G];
        const int g = (desc[GGML_SJKVARN_DESC_B_OLD] - S) / G + int(blockIdx.x);
        if (g >= (desc[GGML_SJKVARN_DESC_B] - S) / G) {
            return;
        }
        record = desc[GGML_SJKVARN_DESC_TABLE] ? desc[GGML_SJKVARN_DESC_N_ENTRIES + g] : g;
    } else if (record >= end_record) {
        return;
    }
    const auto & m = tm.base;
    if (record < 0 || uint32_t(record) >= m.records) {
        return;
    }
    const int head = int(blockIdx.y);
    if (head == 0 && threadIdx.x == 0) {
        if (tm.evac_valid != nullptr) {
            tm.evac_valid[record] = 1u;
        }
        // R4-H1: Release barrier + bump per-record generation so any DMA stage-ahead that snapshotted
        // an older generation rejects stale bytes cleanly before installing into m.table!
        if (tm.rec_gen != nullptr) {
            __threadfence_system();
            atomicAdd(tm.rec_gen + record, 1u);
        }
    }
    if (tm.meta_head_bytes == GGML_QSA_META_HEAD_BYTES && m.meta != nullptr) {
        const char * src  = m.host + size_t(record) * m.stride + size_t(head) * (m.stride / m.heads);
        char       * meta = m.meta + (size_t(record) * m.heads + head) * GGML_QSA_META_HEAD_BYTES;
        for (int i = threadIdx.x; i < 384; i += blockDim.x) {
            reinterpret_cast<uint32_t *>(meta)[i] =
                reinterpret_cast<const uint32_t *>(src + (i < 256 ? 32768 : 33024))[i];
        }
    }
    const uint32_t units_per_rec = m.group / m.cells;
    for (uint32_t p = 0; p < units_per_rec; ++p) {
        const int unit = record * int(units_per_rec) + int(p);
        const int slot = m.table[unit];
        if (slot >= 0 && uint32_t(slot) < m.slots) {
            kv_tier_copy_unit_impl(tm, unit, m.card, slot, head);
        } else if ((slot >= int(m.slots) || slot <= -3) && head == 0 && threadIdx.x == 0) {
            // R2-M1: Conditionally clear only the observed tail VMM / stale stage mapping.
            atomicCAS(m.table + unit, slot, -1);
            // The stage slot holds the old bytes: also drop it from stage_page, or a prefetched slot could be mapped again by kv_tier_route_to_stage.
            if (slot <= -3 && m.stage_page != nullptr && uint32_t(-3 - slot) < m.stage_n) {
                atomicCAS(m.stage_page + (-3 - slot), unit, -1);
            }
        }
    }
}

static __global__ void kv_tier_mark_evac_records_kernel(
        const ggml_cuda_tiered_map * d_tm, const uint32_t * rec_ids, uint32_t n_recs, int clear_tail_table) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_recs) {
        return;
    }
    const uint32_t r = rec_ids[i];
    if (r >= tm.base.records) {
        return;
    }
    if (tm.evac_valid != nullptr) {
        tm.evac_valid[r] = 1u;
    }
    if (clear_tail_table && tm.base.cells == tm.base.group && r >= tm.base.slots) {
        // R2-M1: Clear ONLY the original Stage 2 tail VMM mapping (table[r] == int(r));
        // preserve any newer hot-slot (< slots) or staging (<= -3) assignment!
        atomicCAS(tm.base.table + r, int(r), -1);
    }
}

// Live downward hot-slot pool shrink in Stage 3 (H6): evicts slots [new_slots, old_slots) safely
// so freed tail VMM pages can be unmapped without changing m.card or recapturing CUDA graphs.
static __global__ void kv_tier_shrink_slots_kernel(
        const ggml_cuda_tiered_map * d_tm, uint32_t new_slots, uint32_t old_slots) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const auto & m = tm.base;
    const uint32_t s = new_slots + blockIdx.x * blockDim.x + threadIdx.x;
    if (s < old_slots) {
        const int tag = m.tags[s];
        const uint32_t total_units = m.records * (m.group / m.cells);
        if (tag >= 0 && uint32_t(tag) < total_units && m.table[tag] == int(s)) {
            m.table[tag] = -1;
        }
        m.tags[s]  = -1;
        m.stamp[s] = 0u;
        m.ref[s]   = 0;
        if (tm.imp16) {
            tm.imp16[s] = 0u;
        }
        if (tm.pf_slot_epoch) {
            tm.pf_slot_epoch[s] = 0u;
        }
    }
}

// R7-M4: Exact single-block recount of remaining occupied hot slots in [0, new_slots) after shrink
// so ctl[5] never stays inflated above actual live occupancy (preventing false 2-hit admission gating!).
static __global__ void kv_tier_recount_occupied_kernel(
        const ggml_cuda_tiered_map * d_tm, uint32_t new_slots) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const auto & m = tm.base;
    __shared__ uint32_t s_sum[256];
    uint32_t local = 0u;
    for (uint32_t s = threadIdx.x; s < new_slots; s += blockDim.x) {
        if (m.tags[s] >= 0) {
            ++local;
        }
    }
    s_sum[threadIdx.x] = local;
    __syncthreads();
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1u) {
        if (threadIdx.x < stride) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0 && new_slots > 0u) {
        if (m.ctl[1] >= new_slots) {
            m.ctl[1] %= new_slots;
        }
        m.ctl[5] = s_sum[0];
    }
}

// Ingest F32 decode-time importance scores from LSA unit-LSE or QSA lightning indexer into unit_imp[0..total_units-1].
// Supports both linear (non-paged) and paged multi-user caches (via optional desc physical record table).
static __global__ void kv_tier_ingest_scores_kernel(
        uint16_t * unit_imp, uint32_t total_units, uint32_t unit_cells, uint32_t group_cells,
        uint32_t records, uint32_t sink_cells, const int32_t * desc,
        const float * scores, int64_t n_score_units, int64_t n_rows, int64_t row_stride,
        uint32_t score_unit_cells) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (n_score_units <= 0 || n_rows <= 0 || unit_cells == 0 || group_cells == 0) {
        return;
    }
    const uint32_t units_per_rec = max(1u, group_cells / unit_cells);
    uint32_t phys_unit = idx;
    uint32_t log_unit  = idx;
    if (desc != nullptr && desc[GGML_SJKVARN_DESC_TABLE] != 0) {
        const int S  = desc[GGML_SJKVARN_DESC_S];
        const int B  = desc[GGML_SJKVARN_DESC_B];
        const int G  = desc[GGML_SJKVARN_DESC_G];
        const int ng = (G > 0 && B > S) ? ((B - S) / G) : 0;
        const uint32_t g = idx / units_per_rec;
        const uint32_t p = idx % units_per_rec;
        if (int(g) >= ng) {
            return;
        }
        const int r = desc[GGML_SJKVARN_DESC_N_ENTRIES + g];
        if (r < 0 || uint32_t(r) >= records) {
            return;
        }
        phys_unit = uint32_t(r) * units_per_rec + p;
        log_unit  = g * units_per_rec + p;
    }
    if (phys_unit >= total_units) {
        return;
    }
    const uint32_t su_cells   = max(1u, score_unit_cells);
    const int64_t  first_cell = int64_t(sink_cells) + int64_t(log_unit) * int64_t(unit_cells);
    const int64_t  last_cell  = first_cell + int64_t(unit_cells) - 1;
    const int64_t  su0        = first_cell / int64_t(su_cells);
    const int64_t  su1        = min(n_score_units - 1, last_cell / int64_t(su_cells));
    if (su0 >= n_score_units) {
        // R4-M2: Explicitly clear unscored units so persistent logical/physical scores never retain stale values!
        unit_imp[phys_unit] = 0u;
        return;
    }
    float mx = -1.0e30f;
    for (int64_t r = 0; r < n_rows; ++r) {
        const float * row = scores + r * row_stride;
        for (int64_t su = su0; su <= su1; ++su) {
            const float v = row[su];
            if (isfinite(v) && v > mx) {
                mx = v;
            }
        }
    }
    if (mx <= -1.0e29f) {
        // R4-M2: All scores nonfinite -> explicitly clear to 0 (no stale carryover across resolves)!
        unit_imp[phys_unit] = 0u;
        return;
    }
    const float clamped = fminf(fmaxf(mx * 0.25f, -12.0f), 12.0f);
    const float sig     = 1.0f / (1.0f + expf(-clamped));
    const uint16_t q    = uint16_t(fminf(65535.0f, fmaxf(1.0f, sig * 65535.0f)));
    unit_imp[phys_unit] = q;
}

// R3-H4 + R4-M2: Scatter persistent logical unit scores (reduced synchronously inside ingest_scores()) into
// physical unit_imp[] inside prepare_* using the scheduler-managed device-local descriptor!
static __global__ void kv_tier_scatter_paged_scores_kernel(
        uint16_t * unit_imp, const uint16_t * logical_unit_imp,
        uint32_t total_units, uint32_t unit_cells, uint32_t group_cells,
        uint32_t records, const int32_t * desc) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (!desc || idx >= total_units || unit_cells == 0 || group_cells == 0) {
        return;
    }
    const uint32_t units_per_rec = max(1u, group_cells / unit_cells);
    if (desc[GGML_SJKVARN_DESC_TABLE] == 0) {
        unit_imp[idx] = logical_unit_imp[idx];
        return;
    }
    const int S  = desc[GGML_SJKVARN_DESC_S];
    const int B  = desc[GGML_SJKVARN_DESC_B];
    const int G  = desc[GGML_SJKVARN_DESC_G];
    const int ng = (G > 0 && B > S) ? ((B - S) / G) : 0;
    const uint32_t g = idx / units_per_rec;
    const uint32_t p = idx % units_per_rec;
    if (int(g) >= ng) {
        return;
    }
    const int r = desc[GGML_SJKVARN_DESC_N_ENTRIES + g];
    if (r < 0 || uint32_t(r) >= records) {
        return;
    }
    const uint32_t phys_unit = uint32_t(r) * units_per_rec + p;
    if (phys_unit < total_units) {
        // R4-M2: Write unconditionally (including 0u for unscored/nonfinite units) to clear any stale score!
        unit_imp[phys_unit] = logical_unit_imp[idx];
    }
}

// R6-M1: Ingest QSA concatenated multi-user indexer_score [n_pool, n_rows] using pool_idxs[ip * kpool]
// into compacted device-owned (logical_unit_imp, logical_pool_cell, logical_pool_mask) records!
static __global__ void kv_tier_ingest_qsa_pool_scores_kernel(
        uint16_t * out_imp, int32_t * out_cell, uint32_t * out_mask,
        uint32_t * out_count, uint32_t out_cap,
        const float * scores, int64_t n_pool, int64_t n_rows, int64_t row_stride,
        const char * pool_idxs_bytes, size_t pidx_row_bytes,
        uint32_t sink_cells, uint32_t n_kv_sentinel) {
    const int64_t ip = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (ip >= n_pool || n_rows <= 0 || !scores || !pool_idxs_bytes || !out_count || out_cap == 0u) {
        return;
    }
    const int32_t local_cell = *reinterpret_cast<const int32_t *>(pool_idxs_bytes + size_t(ip) * pidx_row_bytes);
    if (local_cell < int32_t(sink_cells) || (n_kv_sentinel > 0u && uint32_t(local_cell) >= n_kv_sentinel)) {
        return;
    }
    const int64_t capped_rows = min(n_rows, int64_t(32));
    float mx = -1.0e30f;
    uint32_t tmask = 0u;
    for (int64_t r = 0; r < capped_rows; ++r) {
        const float v = scores[r * row_stride + ip];
        if (isfinite(v)) {
            tmask |= (1u << uint32_t(r));
            if (v > mx) {
                mx = v;
            }
        }
    }
    if (tmask == 0u || mx <= -1.0e29f) {
        return;
    }
    const float clamped = fminf(fmaxf(mx * 0.25f, -12.0f), 12.0f);
    const float sig     = 1.0f / (1.0f + expf(-clamped));
    const uint16_t q    = uint16_t(fminf(65535.0f, fmaxf(1.0f, sig * 65535.0f)));
    const uint32_t dst  = atomicAdd(out_count, 1u);
    if (dst < out_cap) {
        out_imp[dst]  = q;
        out_cell[dst] = local_cell;
        out_mask[dst] = tmask;
    }
}

// R6-M1: Clear all sealed physical units belonging to `desc` before scattering active stream pool scores.
static __global__ void kv_tier_zero_desc_imp_kernel(
        uint16_t * unit_imp, uint32_t total_units, uint32_t unit_cells, uint32_t group_cells,
        uint32_t records, const int32_t * desc) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (!desc || !unit_imp || idx >= total_units || unit_cells == 0u || group_cells == 0u) {
        return;
    }
    const uint32_t upr = max(1u, group_cells / unit_cells);
    const int S = desc[GGML_SJKVARN_DESC_S];
    const int B = desc[GGML_SJKVARN_DESC_B];
    const int G = desc[GGML_SJKVARN_DESC_G];
    const int ng = (G > 0 && B > S) ? ((B - S) / G) : 0;
    const uint32_t g = idx / upr;
    const uint32_t p = idx % upr;
    if (int(g) >= ng) {
        return;
    }
    const bool paged = desc[GGML_SJKVARN_DESC_TABLE] != 0;
    const int r = paged ? desc[GGML_SJKVARN_DESC_N_ENTRIES + g] : int(g);
    if (r < 0 || uint32_t(r) >= records) {
        return;
    }
    const uint32_t phys_unit = uint32_t(r) * upr + p;
    if (phys_unit < total_units) {
        unit_imp[phys_unit] = 0u;
    }
}

// R6-M1: Scatter compacted QSA pool scores matching `stream_row_mask` into physical unit_imp[] via `desc`!
static __global__ void kv_tier_scatter_qsa_pool_scores_kernel(
        uint16_t * unit_imp, const uint16_t * pool_imp, const int32_t * pool_cell, const uint32_t * pool_mask,
        const uint32_t * pool_count, uint32_t pool_cap,
        uint32_t total_units, uint32_t unit_cells, uint32_t group_cells, uint32_t records,
        const int32_t * desc, uint32_t stream_row_mask, uint32_t score_unit_cells) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (!desc || !unit_imp || !pool_count || unit_cells == 0u || group_cells == 0u) {
        return;
    }
    const uint32_t n_live = min(*pool_count, pool_cap);
    if (idx >= n_live) {
        return;
    }
    if ((pool_mask[idx] & stream_row_mask) == 0u) {
        return;
    }
    const int S = desc[GGML_SJKVARN_DESC_S];
    const int B = desc[GGML_SJKVARN_DESC_B];
    const int G = desc[GGML_SJKVARN_DESC_G];
    const int ng = (G > 0 && B > S) ? ((B - S) / G) : 0;
    const bool paged = desc[GGML_SJKVARN_DESC_TABLE] != 0;
    const uint32_t upr = max(1u, group_cells / unit_cells);
    const uint32_t span = max(unit_cells, score_unit_cells);
    const int c0 = pool_cell[idx];
    const uint16_t q = pool_imp[idx];
    for (uint32_t dc = 0; dc < span; dc += unit_cells) {
        const int c = c0 + int(dc);
        if (c < S || c >= B) {
            continue;
        }
        const int g = (c - S) / G;
        if (g < 0 || g >= ng) {
            continue;
        }
        const int r = paged ? desc[GGML_SJKVARN_DESC_N_ENTRIES + g] : g;
        if (r < 0 || uint32_t(r) >= records) {
            continue;
        }
        const uint32_t sub = uint32_t((c - S) % G) / unit_cells;
        const uint32_t phys_unit = uint32_t(r) * upr + sub;
        if (phys_unit < total_units) {
            unit_imp[phys_unit] = q;
        }
    }
}

// R4-H1: Snapshot per-record generation on ctx.stream() strictly BEFORE forking stage_stream for ahead DMA!
static __global__ void kv_tier_snapshot_gen_kernel(
        const ggml_cuda_tiered_map * d_tm) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const auto & m = tm.base;
    if (!tm.ahead_applied_dev || !tm.ahead_snap_gen || !tm.rec_gen || m.stage_n == 0) {
        return;
    }
    const uint32_t k = min(uint32_t(max(0, tm.ahead_applied_dev[0])), m.stage_n);
    const uint32_t units_per_rec = max(1u, m.group / m.cells);
    for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < k; j += gridDim.x * blockDim.x) {
        const int u = tm.ahead_applied_dev[1 + j];
        const uint32_t rec = (u >= 0) ? (uint32_t(u) / units_per_rec) : m.records;
        tm.ahead_snap_gen[j] = (rec < m.records) ? tm.rec_gen[rec] : 0xFFFFFFFFu;
    }
}

// R4-M5: Asynchronous ahead-staging unpack kernel on stage_stream for repacked codecs (16-cell strips & 4-cell QSA).
static __global__ void kv_tier_copy_ahead_repacked_kernel(
        const ggml_cuda_tiered_map * d_tm) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const auto & m = tm.base;
    if (!m.stage || !tm.ahead_applied_dev || m.stage_n == 0) {
        return;
    }
    const uint32_t k = min(uint32_t(max(0, tm.ahead_applied_dev[0])), m.stage_n);
    const uint32_t total_units = m.records * max(1u, m.group / m.cells);
    for (uint32_t j = blockIdx.x; j < k; j += gridDim.x) {
        const int u = tm.ahead_applied_dev[1 + j];
        if (u >= 0 && uint32_t(u) < total_units) {
            kv_tier_copy_unit_ahead_impl(tm, u, m.stage, int(j), int(blockIdx.y));
        }
    }
}

static __device__ __forceinline__ bool kv_tier_victim_ok(
        const ggml_cuda_tiered_map & tm, uint32_t slot, uint32_t epoch) {
    const auto & m = tm.base;
    const int tag = m.tags[slot];
    if (tag < 0) {
        return true; // empty slot: highest priority victim
    }
    if (uint32_t(tag) < tm.sink_units) {
        return false; // never evict sink units
    }
    if (m.protect <= 1u) {
        if (m.stamp[slot] == epoch) {
            return false;
        }
    } else {
        if (m.stamp[slot] <= epoch && (epoch - m.stamp[slot]) < m.protect) {
            return false;
        }
    }
    if (tm.evac_valid != nullptr) {
        const uint32_t rec = uint32_t(tag) / (m.group / m.cells);
        if (rec < m.records && tm.evac_valid[rec] == 0u) {
            return false; // Stage 2 safety: do not evict before D2H mirror completes
        }
    }
    return true;
}

static __device__ __forceinline__ void kv_tier_route_to_stage(
        const ggml_cuda_tiered_map & tm, int unit) {
    const auto & m = tm.base;
    if (m.stage != nullptr && m.stage_n > 0 && m.stage_ctl != nullptr && m.stage_page != nullptr) {
        // R5-H4: If `unit` is ALREADY validly preloaded in the ahead prefix [0..stage_ctl[1]),
        // reuse its existing ahead slot without wasting a new stage slot or re-copying!
        const uint32_t k_ahead = min(m.stage_ctl[1], m.stage_n);
        for (uint32_t j = 0; j < k_ahead; ++j) {
            if (m.stage_page[j] == unit) {
                m.table[unit] = -3 - int(j);
                if (tm.stage_hit != nullptr) {
                    tm.stage_hit[j] = 1u;
                }
                return;
            }
        }
        const uint32_t k = atomicAdd(m.stage_ctl, 1u);
        if (k < m.stage_n) {
            m.stage_page[k] = unit;
            m.table[unit]   = -3 - int(k);
            atomicAdd(reinterpret_cast<unsigned long long *>(m.stage_ctl + 2), 1ULL);
            return;
        }
    }
    m.table[unit] = -1; // fallback to pinned host master
    if (tm.pf_stats != nullptr && tm.overflow_epoch != nullptr) {
        const uint32_t epoch = m.ctl[0];
        if (ggml_kv_tier_overflow_is_new(atomicExch(tm.overflow_epoch + unit, epoch), epoch)) {
            atomicAdd(reinterpret_cast<unsigned long long *>(tm.pf_stats + 8), 1ULL);
        }
    }
}

static __device__ __forceinline__ uint16_t kv_tier_score_for_unit(
        const ggml_cuda_tiered_map & tm, int unit, const float * explicit_scores, int explicit_idx) {
    if (explicit_scores != nullptr && explicit_idx >= 0) {
        const float v = explicit_scores[explicit_idx];
        if (isfinite(v)) {
            const float c = fminf(fmaxf(v * 0.25f, -12.0f), 12.0f);
            const float s = 1.0f / (1.0f + expf(-c));
            return uint16_t(fminf(65535.0f, fmaxf(1.0f, s * 65535.0f)));
        }
    }
    if (tm.unit_imp != nullptr && unit >= 0) {
        return tm.unit_imp[unit];
    }
    return 0u;
}

// Common device mark helper: atomic imp16 EMA on hits, race-free 2-hit admission filter on misses,
// and exact look-ahead prefetch hit accounting (pf_slot_epoch).
static __device__ __forceinline__ void kv_tier_mark_one_unit(
        const ggml_cuda_tiered_map & tm, int u, uint32_t epoch, uint16_t score_q,
        bool use_admit, uint32_t admit_win) {
    const auto & m = tm.base;
    const int slot = atomicCAS(m.table + u, -1, -2);
    if (slot >= 0) {
        // Hit in VRAM! Note: in Stage 2 in-place mode, tail records have slot >= m.slots (pinned VMM).
        if (uint32_t(slot) < m.slots) {
            atomicExch(m.stamp + slot, epoch);
            atomicExch(m.ref + slot, 1);
            if (tm.pf_slot_epoch != nullptr &&
                atomicCAS(tm.pf_slot_epoch + slot, epoch, 0u) == epoch &&
                tm.pf_stats != nullptr) {
                atomicAdd(reinterpret_cast<unsigned long long *>(tm.pf_stats + 2), 1ULL);
            }
            if (tm.imp16 != nullptr) {
                kv_tier_atomic_ema_imp(tm.imp16 + slot, score_q);
            }
        }
        if (tm.seen_unit != nullptr) {
            atomicExch(tm.seen_unit + u, epoch);
        }
    } else if (slot == -1) {
        bool admit = true;
        if (use_admit && uint32_t(u) >= tm.sink_units) {
            const uint32_t prev = atomicExch(tm.seen_unit + u, epoch);
            // Require a hit in a distinct prior resolve within admit_win (prev != epoch prevents
            // duplicate-miss threads in the same resolve from falsely passing 2-hit on stage overflow).
            if (prev == 0u || prev == epoch || prev > epoch || (epoch - prev) > admit_win) {
                admit = false;
            }
        } else if (tm.seen_unit != nullptr) {
            atomicExch(tm.seen_unit + u, epoch);
        }
        if (!admit) {
            kv_tier_route_to_stage(tm, u);
        } else {
            const uint32_t miss = atomicAdd(m.ctl + 2, 1u);
            if (miss < m.slots) {
                m.miss_page[miss] = u;
                m.miss_slot[miss] = -1; // host PCIe source (not pre-staged)
            } else {
                kv_tier_route_to_stage(tm, u);
            }
        }
    } else if (slot <= -3) {
        // R5-H4 + Stage-backed J3 prefetch: unit was preloaded into ahead/prefetch stage slot `st_idx = -3 - slot`.
        // Apply normal 2-hit / hot-slot admission accounting, count exact single prefetch hits, and promote
        // via VRAM->VRAM copy (miss_slot = st_idx) when 2-hit admission triggers!
        const uint32_t st_idx  = uint32_t(-3 - slot);
        const bool     from_pf = (m.stage_ctl != nullptr) && (st_idx < m.stage_ctl[1]);
        bool admit = true;
        if (use_admit && uint32_t(u) >= tm.sink_units) {
            const uint32_t prev = atomicExch(tm.seen_unit + u, epoch);
            if (prev == 0u || prev == epoch || prev > epoch || (epoch - prev) > admit_win) {
                admit = false;
            }
        } else if (tm.seen_unit != nullptr) {
            atomicExch(tm.seen_unit + u, epoch);
        }
        if (!admit) {
            if (tm.stage_hit != nullptr && st_idx < m.stage_n) {
                if (atomicCAS(tm.stage_hit + st_idx, 0u, 1u) == 0u && from_pf && tm.pf_stats != nullptr) {
                    atomicAdd(reinterpret_cast<unsigned long long *>(tm.pf_stats + 2), 1ULL);
                }
            }
        } else if (atomicCAS(m.table + u, slot, -2) == slot) {
            if (tm.stage_hit != nullptr && st_idx < m.stage_n) {
                const uint32_t prev_sh = atomicExch(tm.stage_hit + st_idx, 2u);
                if (prev_sh == 0u && from_pf && tm.pf_stats != nullptr) {
                    atomicAdd(reinterpret_cast<unsigned long long *>(tm.pf_stats + 2), 1ULL);
                }
            }
            const uint32_t miss = atomicAdd(m.ctl + 2, 1u);
            if (miss < m.slots) {
                m.miss_page[miss] = u;
                m.miss_slot[miss] = (from_pf && st_idx < uint32_t(KV_TIER_SRC_PROBATION - 1)) ? int(st_idx) : -1;
                if (from_pf && tm.pf_stats != nullptr) {
                    atomicAdd(reinterpret_cast<unsigned long long *>(tm.pf_stats + 7), 1ULL);
                }
            } else {
                // Overflowed miss queue: restore ahead stage mapping cleanly with zero copy!
                m.table[u] = slot;
                if (tm.stage_hit != nullptr && st_idx < m.stage_n) {
                    tm.stage_hit[st_idx] = 1u;
                }
            }
        }
    }
}

// Reset stage entries from the previous resolve of this layer back to -1, clear stage_hit[],
// atomically apply any armed DMA/async-ahead prefix after verifying per-record generation parity,
// and ALWAYS bump ahead_ctl_dev[1] (reset_done) for BOTH armed and unarmed resets (R5-B2 + R5-H4)!
static __global__ void kv_tier_stage_reset_kernel(const ggml_cuda_tiered_map * d_tm) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const auto & m = tm.base;
    if (!m.stage_ctl || !m.stage_page || m.stage_n == 0) {
        if (blockIdx.x == 0 && threadIdx.x == 0 && tm.ahead_ctl_dev != nullptr) {
            __threadfence_system();
            atomicAdd(tm.ahead_ctl_dev + 1, 1);
        }
        return;
    }
    const uint32_t units_per_rec = max(1u, m.group / m.cells);
    const uint32_t total_units   = m.records * units_per_rec;
    // Stage-backed J3 prefetch already cleared prior resolve's stage entries and installed [0..k_pf)
    // in m.stage_page/m.table on b->pf_stream: preserve [0..k_pf) intact and clear stage_hit!
    const uint32_t k_pf = min(m.stage_ctl[6], m.stage_n);
    if (k_pf > 0u) {
        if (tm.stage_hit != nullptr) {
            for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < m.stage_n; i += gridDim.x * blockDim.x) {
                tm.stage_hit[i] = 0u;
            }
        }
        __syncthreads();
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            m.stage_ctl[0] = k_pf;
            m.stage_ctl[1] = k_pf;
            m.stage_ctl[6] = 0u;
            if (tm.ahead_ctl_dev != nullptr) {
                __threadfence_system();
                atomicAdd(tm.ahead_ctl_dev + 1, 1);
            }
        }
        return;
    }
    const uint32_t n = min(m.stage_ctl[0], m.stage_n);
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int u = m.stage_page[i];
        if (u >= 0 && uint32_t(u) < total_units && m.table[u] == -3 - int(i)) {
            m.table[u] = -1;
        }
    }
    if (tm.stage_hit != nullptr) {
        for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < m.stage_n; i += gridDim.x * blockDim.x) {
            tm.stage_hit[i] = 0u;
        }
    }
    __syncthreads();
    __shared__ int32_t  s_armed;
    __shared__ uint32_t s_k;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        m.stage_ctl[0] = 0u;
        m.stage_ctl[1] = 0u;
        s_armed = 0;
        s_k     = 0u;
        if (tm.ahead_ctl_dev != nullptr && tm.ahead_applied_dev != nullptr &&
            tm.ahead_snap_gen != nullptr && tm.rec_gen != nullptr) {
            s_armed = tm.ahead_ctl_dev[0];
            if (s_armed != 0) {
                s_k = min(uint32_t(max(0, tm.ahead_applied_dev[0])), m.stage_n);
            }
        }
    }
    __syncthreads();
    if (s_armed != 0) {
        const uint32_t k = s_k;
        for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < k; j += gridDim.x * blockDim.x) {
            const int u = tm.ahead_applied_dev[1 + j];
            const uint32_t rec = (u >= 0) ? (uint32_t(u) / units_per_rec) : m.records;
            // R4-H1: Reject any prefetched unit whose backing record was resealed/rewritten since fork!
            if (u >= 0 && uint32_t(u) < total_units && rec < m.records &&
                tm.rec_gen[rec] == tm.ahead_snap_gen[j]) {
                m.stage_page[j] = u;
                atomicCAS(m.table + u, -1, -3 - int(j));
            } else {
                m.stage_page[j] = -1;
            }
        }
        __syncthreads();
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            m.stage_ctl[0] = k;
            m.stage_ctl[1] = k; // skip [0..k) in kv_tier_copy_staged_kernel
            if (tm.pf_stats != nullptr) {
                tm.pf_stats[17] += uint64_t(k);
            }
            tm.ahead_ctl_dev[0] = 0;
        }
    }
    // R5-B2: ALWAYS publish reset completion (armed AND unarmed!) so host NEVER arms a new ahead
    // request while ANY earlier reset kernel is still pending on GPU!
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0 && tm.ahead_ctl_dev != nullptr) {
        __threadfence_system();
        atomicAdd(tm.ahead_ctl_dev + 1, 1);
    }
}

// Advance epoch (handling uint32 wraparound cleanly) and reset per-resolve counters.
static __global__ void kv_tier_begin_epoch_kernel(const ggml_cuda_tiered_map * d_tm) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const auto & m = tm.base;
    __shared__ uint32_t wrapped;
    if (threadIdx.x == 0) {
        uint32_t next_ep = m.ctl[0] + 1u;
        wrapped = (next_ep == 0u) ? 1u : 0u;
        if (next_ep == 0u) {
            next_ep = 1u;
        }
        m.ctl[0] = next_ep;
        m.ctl[2] = 0u; // queued misses
        m.ctl[3] = 1u; // active flag (for QSA kernels)
        m.ctl[4] = 0u; // assigned count
        if (tm.pf_stats != nullptr) {
            tm.pf_stats[3] += 1ULL; // own_resolves
        }
    }
    __syncthreads();
    if (wrapped) {
        for (uint32_t s = threadIdx.x; s < m.slots; s += blockDim.x) {
            m.stamp[s] = 0u;
            if (tm.pf_slot_epoch != nullptr) {
                tm.pf_slot_epoch[s] = 0u;
            }
        }
        const uint32_t total_units = m.records * (m.group / m.cells);
        if (tm.seen_unit != nullptr) {
            for (uint32_t u = threadIdx.x; u < total_units; u += blockDim.x) {
                tm.seen_unit[u] = 0u;
            }
        }
        if (tm.overflow_epoch != nullptr) {
            for (uint32_t u = threadIdx.x; u < total_units; u += blockDim.x) {
                tm.overflow_epoch[u] = 0u;
            }
        }
        for (uint32_t p = threadIdx.x; p < tm.prob.n; p += blockDim.x) {
            tm.prob.stamp[p] = 0u;
        }
    }
}

// Mark phase for explicit unit IDs (used by unit tests).
static __global__ void kv_tier_mark_units_body_kernel(
        const ggml_cuda_tiered_map * d_tm, const int32_t * unit_ids, const float * unit_scores, uint32_t n_units) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const auto & m = tm.base;
    const uint32_t epoch       = m.ctl[0];
    const uint32_t total_units = m.records * (m.group / m.cells);
    // R4-M3: 2-hit admission works independently of staging (rejected misses fall back cleanly to host master -1).
    const bool     use_admit   = (tm.admit_2hit != 0u) && (tm.seen_unit != nullptr) && (m.ctl[5] >= m.slots);
    const uint32_t admit_win   = ggml_kv_tier_admit_window(m.protect, tm.admit_win);

    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_units; i += gridDim.x * blockDim.x) {
        const int u = unit_ids[i];
        if (u < 0 || uint32_t(u) >= total_units) {
            continue;
        }
        const uint16_t score_q = kv_tier_score_for_unit(tm, u, unit_scores, int(i));
        if (tm.unit_imp != nullptr && score_q > 0u) {
            tm.unit_imp[u] = score_q;
        }
        kv_tier_mark_one_unit(tm, u, epoch, score_q, use_admit, admit_win);
    }
}

// Mark phase of the strips that a kernel has read by itself, see ggml_cuda_kv_tier_strips_of
static __global__ void kv_tier_mark_wanted_kernel(const ggml_cuda_tiered_map * d_tm, uint8_t * want, uint32_t n_units) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const uint32_t epoch = tm.base.ctl[0];
    for (uint32_t u = blockIdx.x*blockDim.x + threadIdx.x; u < n_units; u += gridDim.x*blockDim.x) {
        if (want[u]) {
            want[u] = 0;
            kv_tier_mark_one_unit(tm, (int) u, epoch, tm.unit_imp ? tm.unit_imp[u] : 0u, false, 0u);
        }
    }
}

// Mark phase from LSA live-record list(s) (16-cell scalar 4/4 strips; supports both n_lists == 1 and per-head n_lists > 1).
// One CTA: a thread per live record, its strips in order. More CTAs (GGML_KV_TIER_MARK_CTA): a thread per (record, strip).
// kv_tier_mark_one_unit keeps no CTA-local state: every shared field is a device-scope atomic or a store by the one thread
// that claimed the unit (table CAS) or the miss index, so the split only changes which thread wins a race, as before.
static __global__ void kv_tier_mark_strip_lists_kernel(
        const ggml_cuda_tiered_map * d_tm, const int32_t * desc, const int32_t * lists, int n_lists, int list_stride) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const auto & m = tm.base;
    const uint32_t epoch     = m.ctl[0];
    const bool     use_admit = (tm.admit_2hit != 0u) && (tm.seen_unit != nullptr) && (m.ctl[5] >= m.slots);
    const uint32_t admit_win = ggml_kv_tier_admit_window(m.protect, tm.admit_win);
    constexpr int  P         = 128 / GGML_LSA_STRIP_CELLS;

    const int per = gridDim.x == 1 ? 1 : P; // work items per live record

    for (int li = 0; li < n_lists; ++li) {
        const int32_t * list = lists + size_t(li) * size_t(list_stride);
        const int n_live = list[0];
        for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_live * per; i += gridDim.x * blockDim.x) {
            const int      o      = i / per;
            const uint32_t e      = uint32_t(list[1 + o]);
            const int      g      = int(e & 0xFFFFFFu);
            const int      sm     = int(e >> 24);
            const int      record = desc[GGML_SJKVARN_DESC_TABLE] ? desc[GGML_SJKVARN_DESC_N_ENTRIES + g] : g;
            if (record < 0 || uint32_t(record) >= m.records) {
                continue;
            }
            const int sl0 = per == 1 ? 0 : i % per;
            for (int sl = sl0; sl < (per == 1 ? P : sl0 + 1); ++sl) {
                if (!((sm >> sl) & 1)) {
                    continue;
                }
                const int u = record * P + sl;
                const uint16_t score_q = tm.unit_imp ? tm.unit_imp[u] : 0u;
                kv_tier_mark_one_unit(tm, u, epoch, score_q, use_admit, admit_win);
            }
        }
    }
}

// Mark phase for 128-cell LSA low-bit record pages: supports F16 masks (single & multi-head) AND packed I32 masks.
static __global__ void kv_tier_mark_page_mask_kernel(
        const ggml_cuda_tiered_map * d_tm, const int32_t * desc,
        const char * mask, size_t row_pitch_bytes, size_t head_pitch_bytes,
        int nrows, int nheads_mask, int mask_n, int mask_kind) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const auto & m = tm.base;
    const int g    = int(blockIdx.x * (blockDim.x / WARP_SIZE) + threadIdx.x / WARP_SIZE);
    const int lane = int(threadIdx.x % WARP_SIZE);
    const int S    = desc[GGML_SJKVARN_DESC_S];
    const int B    = desc[GGML_SJKVARN_DESC_B];
    const int G    = desc[GGML_SJKVARN_DESC_G];
    if (G != GGML_LSA_PAGE_CELLS || g >= (B - S) / G) {
        return;
    }
    bool live = false;
    const int pos_base = S + g * G;
    for (int h = 0; h < nheads_mask && !live; ++h) {
        const char * m_h = mask + size_t(h) * head_pitch_bytes;
        for (int r = 0; r < nrows && !live; ++r) {
            const char * row = m_h + size_t(r) * row_pitch_bytes;
            bool any = false;
            if (mask_kind == 0) {
                const half * hrow = reinterpret_cast<const half *>(row);
                for (int i = lane; i < G; i += WARP_SIZE) {
                    const int pos = pos_base + i;
                    if (pos < mask_n) {
                        any |= (__half2float(hrow[pos]) != -INFINITY);
                    }
                }
            } else {
                const uint32_t * wrow = reinterpret_cast<const uint32_t *>(row);
                for (int i = lane; i < G; i += WARP_SIZE) {
                    const int pos = pos_base + i;
                    if (pos < mask_n) {
                        any |= (((wrow[pos >> 5] >> (pos & 31)) & 1u) != 0u);
                    }
                }
            }
            live = __any_sync(0xffffffffu, any);
        }
    }
    if (lane != 0 || !live) {
        return;
    }
    const int record = desc[GGML_SJKVARN_DESC_TABLE] ? desc[GGML_SJKVARN_DESC_N_ENTRIES + g] : g;
    if (record < 0 || uint32_t(record) >= m.records) {
        return;
    }
    const uint32_t epoch     = m.ctl[0];
    const uint16_t score_q   = tm.unit_imp ? tm.unit_imp[record] : 0u;
    const bool     use_admit = (tm.admit_2hit != 0u) && (tm.seen_unit != nullptr) && (m.ctl[5] >= m.slots);
    const uint32_t admit_win = ggml_kv_tier_admit_window(m.protect, tm.admit_win);
    kv_tier_mark_one_unit(tm, record, epoch, score_q, use_admit, admit_win);
}

// Mark phase for QSA 4-cell pages (reuses QSA resolve_ids + mask_kind 0/1/2).
static __global__ void kv_tier_mark_qsa_kernel(
        const ggml_cuda_tiered_map * d_tm, const int32_t * desc,
        const int32_t * ids, size_t ids_pitch, int n_ids, int queries,
        const char * mask, size_t mask_pitch, int mask_n, int mask_kind) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const auto & m = tm.base;
    const uint32_t epoch     = m.ctl[0];
    const int      S         = desc[GGML_SJKVARN_DESC_S];
    const int      B         = desc[GGML_SJKVARN_DESC_B];
    const int      G         = desc[GGML_SJKVARN_DESC_G];
    const int      ng        = (B - S) / G;
    const bool     paged     = desc[GGML_SJKVARN_DESC_TABLE] != 0;
    const bool     use_admit = (tm.admit_2hit != 0u) && (tm.seen_unit != nullptr) && (m.ctl[5] >= m.slots);
    const uint32_t admit_win = ggml_kv_tier_admit_window(m.protect, tm.admit_win);
    constexpr int  P         = 128 / GGML_QSA_PAGE_CELLS;

    for (int idx = threadIdx.x; idx < n_ids * queries; idx += blockDim.x) {
        const int q_row = idx / n_ids;
        const int j     = idx % n_ids;
        const int pos   = reinterpret_cast<const int32_t *>(reinterpret_cast<const char *>(ids) + q_row * ids_pitch)[j];
        if (pos < S || pos >= B || pos >= mask_n) {
            continue;
        }
        bool kept = true;
        if (mask_kind == 0) {
            kept = __half2float(reinterpret_cast<const half *>(mask + q_row * mask_pitch)[pos]) > -INFINITY;
        } else if (mask_kind == 1) {
            const uint32_t word = reinterpret_cast<const uint32_t *>(mask + q_row * mask_pitch)[pos >> 5];
            kept = ((word >> (pos & 31)) & 1u) != 0u;
        }
        if (!kept) {
            continue;
        }
        const int g = (pos - S) / G;
        if (g < 0 || g >= ng) {
            continue;
        }
        const int record = paged ? desc[GGML_SJKVARN_DESC_N_ENTRIES + g] : g;
        if (record < 0 || uint32_t(record) >= m.records) {
            continue;
        }
        const int page = record * P + ((pos - S) % G) / GGML_QSA_PAGE_CELLS;
        const uint16_t score_q = tm.unit_imp ? tm.unit_imp[page] : 0u;
        kv_tier_mark_one_unit(tm, page, epoch, score_q, use_admit, admit_win);
    }
}

// R6-H1: Mark phase for QSA Split-K kv_rows route (GGML_CUDA_Q4P_QSATOPK / LLAMA_QSA_ROWS_PACKED, src[7] == nullptr).
// Mirrors q4p_qsa_fattn_splitk_kernel's exact kv_rows + counts + optional packed I32 mask indexing!
static __global__ void kv_tier_mark_qsa_kv_rows_kernel(
        const ggml_cuda_tiered_map * d_tm, const int32_t * desc,
        const int32_t * kv_rows, int n_res, int n_slices,
        const int32_t * counts, const char * mask,
        size_t mask_nb1_w, size_t mask_nb3_w, int mask_ne3, int mask_is_f16, size_t mask_nb1_b, size_t mask_nb3_b,
        int queries) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const auto & m = tm.base;
    const uint32_t epoch     = m.ctl[0];
    const int      S         = desc[GGML_SJKVARN_DESC_S];
    const int      B         = desc[GGML_SJKVARN_DESC_B];
    const int      G         = desc[GGML_SJKVARN_DESC_G];
    const int      vis_end   = max(0, desc[GGML_SJKVARN_DESC_N]);
    const int      lim       = min(B, vis_end);
    const int      ng        = (G > 0 && B > S) ? ((B - S) / G) : 0;
    const bool     paged     = desc[GGML_SJKVARN_DESC_TABLE] != 0;
    const bool     use_admit = (tm.admit_2hit != 0u) && (tm.seen_unit != nullptr) && (m.ctl[5] >= m.slots);
    const uint32_t admit_win = ggml_kv_tier_admit_window(m.protect, tm.admit_win);
    constexpr int  P         = 128 / GGML_QSA_PAGE_CELLS;

    const int total = n_slices * n_res;
    for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
        const int slice = idx / n_res;
        const int j     = idx % n_res;
        const int cnt   = counts ? min(max(0, counts[slice]), n_res) : n_res;
        if (j >= cnt) {
            continue;
        }
        bool kept = (mask == nullptr);
        if (mask != nullptr) {
            const int ms = (mask_ne3 > 0) ? (slice % mask_ne3) : 0;
            if (mask_is_f16) {
                const char * mslice = mask + size_t(ms) * mask_nb3_b;
                for (int q = 0; q < queries; ++q) {
                    const half h = reinterpret_cast<const half *>(mslice + size_t(q) * mask_nb1_b)[j];
                    if (__half2float(h) > -INFINITY) {
                        kept = true;
                        break;
                    }
                }
            } else {
                const uint32_t * mslice = reinterpret_cast<const uint32_t *>(mask) + size_t(ms) * mask_nb3_w;
                const int kb = j >> 5;
                const uint32_t bit = 1u << (j & 31);
                for (int q = 0; q < queries; ++q) {
                    if ((mslice[size_t(q) * mask_nb1_w + kb] & bit) != 0u) {
                        kept = true;
                        break;
                    }
                }
            }
        }
        if (!kept) {
            continue;
        }
        const int pos = kv_rows[size_t(slice) * n_res + j];
        if (pos < S || pos >= lim) {
            continue;
        }
        const int g = (pos - S) / G;
        if (g < 0 || g >= ng) {
            continue;
        }
        const int record = paged ? desc[GGML_SJKVARN_DESC_N_ENTRIES + g] : g;
        if (record < 0 || uint32_t(record) >= m.records) {
            continue;
        }
        const int page = record * P + ((pos - S) % G) / GGML_QSA_PAGE_CELLS;
        const uint16_t score_q = tm.unit_imp ? tm.unit_imp[page] : 0u;
        kv_tier_mark_one_unit(tm, page, epoch, score_q, use_admit, admit_win);
    }
}

// R5-H4 + R5-B2: Compact & publish ONLY actually-used staged units (dropping unselected ahead entries!)
// into zero-copy mapped ahead_mirror_dev, then fence and increment ahead_ctl_dev[2] (assign_done)!
static __device__ void kv_tier_publish_ahead_mirror_impl(const ggml_cuda_tiered_map & tm) {
    const auto & m = tm.base;
    if (tm.ahead_mirror_dev != nullptr && m.stage_ctl != nullptr && m.stage_page != nullptr && m.stage_n > 0) {
        if (threadIdx.x == 0) {
            const uint32_t n_st    = min(m.stage_ctl[0], m.stage_n);
            const uint32_t k_ahead = min(m.stage_ctl[1], n_st);
            uint32_t out_n = 0u;
            // Prefix [0..k_ahead): include ONLY units that were actually selected and stayed in stage!
            for (uint32_t i = 0; i < k_ahead; ++i) {
                const int u = m.stage_page[i];
                if (u >= 0 && (tm.stage_hit == nullptr || tm.stage_hit[i] != 0u)) {
                    tm.ahead_mirror_dev[1 + out_n++] = u;
                }
            }
            // Newly staged misses [k_ahead..n_st): always include!
            for (uint32_t i = k_ahead; i < n_st; ++i) {
                const int u = m.stage_page[i];
                if (u >= 0) {
                    tm.ahead_mirror_dev[1 + out_n++] = u;
                }
            }
            tm.ahead_mirror_dev[0] = int32_t(out_n);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0 && tm.ahead_ctl_dev != nullptr) {
        __threadfence_system();
        atomicAdd(tm.ahead_ctl_dev + 2, 1);
    }
}

// Probation step of one resolve, after every hot and stage slot is assigned: find the misses that probation still holds and mark their copies (prob_hot, prob_staged = how many), then hand out ring slots to the units that were just staged and to the ones evicted from hot slots. The copies themselves run in kv_tier_copy_assigned_kernel, kv_tier_copy_staged_kernel and kv_tier_probation_save_kernel.
static __device__ void kv_tier_probation_plan_impl(
        const ggml_cuda_tiered_map & tm, uint32_t got_hot, uint32_t n_evicted, uint32_t & prob_hot, uint32_t & prob_staged) {
    const auto & m  = tm.base;
    const auto & pb = tm.prob;
    __shared__ uint32_t cursor, inserts, evictions;
    if (threadIdx.x == 0) {
        prob_hot = prob_staged = 0u;
        cursor = inserts = evictions = 0u;
    }
    __syncthreads();
    if (pb.n == 0u || tm.rec_gen == nullptr) {
        return;
    }
    const uint32_t epoch         = m.ctl[0];
    const uint32_t units_per_rec = m.group / m.cells;
    const bool     has_stage     = m.stage_ctl != nullptr && m.stage_page != nullptr && tm.stage_hit != nullptr && m.stage_n > 0u;
    const uint32_t n_st          = has_stage ? min(m.stage_ctl[0], m.stage_n) : 0u;
    const uint32_t k_ahead       = has_stage ? min(m.stage_ctl[1], n_st) : 0u;

    for (uint32_t p = threadIdx.x; p < pb.n; p += blockDim.x) {
        pb.src[p] = 0;
    }
    for (uint32_t i = threadIdx.x; i < got_hot; i += blockDim.x) {
        if ((m.miss_slot[i] >> 20) != 0) {
            continue; // comes from the stage
        }
        const int p = kv_tier_probation_find_unit(tm, m.miss_page[i]);
        if (p >= 0) {
            pb.stamp[p] = epoch;
            m.miss_slot[i] |= KV_TIER_SRC_PROBATION << 20;
            atomicAdd(&prob_hot, 1u);
        }
    }
    for (uint32_t k = k_ahead + threadIdx.x; k < n_st; k += blockDim.x) {
        const int u = m.stage_page[k];
        const int p = u >= 0 ? kv_tier_probation_find_unit(tm, u) : -1;
        if (p >= 0) {
            pb.stamp[p] = epoch;
            tm.stage_hit[k] = KV_TIER_HIT_PROBATION;
            atomicAdd(&prob_staged, 1u);
        }
    }
    __syncthreads();

    auto keep = [&](int unit, int src) {
        if (kv_tier_probation_find_unit(tm, unit) >= 0) {
            return true;
        }
        bool evicted = false;
        if (ggml_kv_tier_probation_insert(pb, &cursor, unit, tm.rec_gen[uint32_t(unit) / units_per_rec], src, epoch, &evicted) < 0) {
            return false;
        }
        atomicAdd(&inserts, 1u);
        if (evicted) {
            atomicAdd(&evictions, 1u);
        }
        return true;
    };
    for (uint32_t k = threadIdx.x; k < n_st; k += blockDim.x) {
        const int u = m.stage_page[k];
        if (u < 0 || m.table[u] != -3 - int(k) || (k < k_ahead && tm.stage_hit[k] != 1u)) {
            continue; // unused prefetch, or promoted to a hot slot
        }
        if (!keep(u, -int(k) - 1)) {
            break;
        }
    }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < min(n_evicted, pb.n); i += blockDim.x) {
        if (!keep(pb.ev_unit[i], pb.ev_slot[i] + 1)) {
            break;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        pb.hand[0] = (pb.hand[0] + min(cursor, pb.n)) % pb.n;
        if (tm.pf_stats != nullptr) {
            tm.pf_stats[9]  += uint64_t(prob_hot + prob_staged);
            tm.pf_stats[10] += uint64_t(prob_hot);
            tm.pf_stats[11] += uint64_t(inserts);
            tm.pf_stats[12] += uint64_t(evictions);
        }
    }
    __syncthreads();
}

// Save the units planned by kv_tier_probation_plan_impl. from_stage = 0 runs before kv_tier_copy_assigned_kernel overwrites the hot slots, from_stage = 1 after the stage copy is joined.
static __global__ void kv_tier_probation_save_kernel(const ggml_cuda_tiered_map * d_tm, int from_stage) {
    const ggml_cuda_tiered_map tm = *d_tm;
    for (uint32_t p = blockIdx.x; p < tm.prob.n; p += gridDim.x) {
        const int src = tm.prob.src[p];
        if (from_stage != 0 && src < 0) {
            kv_tier_copy_slot_impl(tm, tm.base.stage, -src - 1, tm.prob.data, int(p), int(blockIdx.y));
        } else if (from_stage == 0 && src > 0) {
            kv_tier_copy_slot_impl(tm, tm.base.card, src - 1, tm.prob.data, int(p), int(blockIdx.y));
        }
    }
}

// Compact this resolve's actually-used 1-hit staged misses into tm.ahead_snap_gen[0..stage_ctl[7])
// for zero-compute look-ahead on the next step, and update/mirror all pf_stats words to host.
static __device__ void kv_tier_record_prev_stage_and_stats_impl(
        const ggml_cuda_tiered_map & tm, uint32_t got_hot, uint32_t got_hot_pcie, uint32_t n_evicted) {
    const auto & m = tm.base;
    __shared__ uint32_t prob_hot, prob_staged;
    kv_tier_probation_plan_impl(tm, got_hot, n_evicted, prob_hot, prob_staged);
    if (threadIdx.x == 0) {
        uint32_t new_staged_pcie = 0u;
        if (m.stage_ctl != nullptr && m.stage_page != nullptr && m.stage_n > 0u) {
            const uint32_t n_st    = min(m.stage_ctl[0], m.stage_n);
            const uint32_t k_ahead = min(m.stage_ctl[1], n_st);
            new_staged_pcie = n_st - k_ahead;
            // Expected stage demand: the misses that asked for a stage slot (also those that found none) and the prefetched units that were read.
            uint32_t used_ahead = 0u;
            uint32_t xl_hits    = 0u;
            const uint32_t n_xl = min(m.stage_ctl[8], k_ahead);
            for (uint32_t i = 0; i < k_ahead && tm.stage_hit != nullptr; ++i) {
                const uint32_t hit = tm.stage_hit[i] != 0u ? 1u : 0u;
                used_ahead += hit;
                xl_hits    += i < n_xl ? hit : 0u;
            }
            const uint32_t demand = min(m.stage_ctl[0] - k_ahead + used_ahead, m.stage_n);
            m.stage_ctl[4] = ggml_kv_tier_demand_ema(m.stage_ctl[4], demand);
            m.stage_ctl[5] = 1u;
            if (tm.pf_stats != nullptr) {
                tm.pf_stats[15] += uint64_t(xl_hits);
                tm.pf_stats[16] += uint64_t(m.stage_ctl[8] - xl_hits);
            }
            m.stage_ctl[8] = 0u;
            const bool ahead_armed = (tm.ahead_ctl_dev != nullptr && tm.ahead_ctl_dev[0] != 0);
            if (!ahead_armed && tm.ahead_snap_gen != nullptr) {
                uint32_t out_n = 0u;
                for (uint32_t i = 0; i < k_ahead; ++i) {
                    const int u = m.stage_page[i];
                    // Keep prefetched units that were selected and STAYED in stage (stage_hit == 1);
                    // stage_hit == 2 were promoted to m.card, stage_hit == 0 were unused.
                    if (u >= 0 && tm.stage_hit != nullptr && tm.stage_hit[i] == 1u) {
                        tm.ahead_snap_gen[out_n++] = uint32_t(u);
                    }
                }
                for (uint32_t i = k_ahead; i < n_st; ++i) {
                    const int u = m.stage_page[i];
                    if (u >= 0) {
                        tm.ahead_snap_gen[out_n++] = uint32_t(u);
                    }
                }
                m.stage_ctl[7] = out_n;
            }
        }
        if (tm.pf_stats != nullptr) {
            tm.pf_stats[4] += uint64_t(got_hot);
            tm.pf_stats[5] += uint64_t(got_hot_pcie - min(prob_hot, got_hot_pcie));
            tm.pf_stats[6] += uint64_t(new_staged_pcie - min(prob_staged, new_staged_pcie));
            if (tm.pf_stats_host != nullptr) {
                for (int i = 0; i < KV_TIER_PF_STAT_WORDS; ++i) {
                    tm.pf_stats_host[i] = tm.pf_stats[i];
                }
            }
        }
    }
    __syncthreads();
}

// Enhanced CLOCK eviction with K=4 lookahead lowest-imp16 victim selection.
// Block-uniform shared `keep_going` eliminates all divergent-barrier hazards (B6).
static __global__ void kv_tier_assign_clock_kernel(const ggml_cuda_tiered_map * d_tm) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const auto & m = tm.base;
    __shared__ uint32_t epoch, assigned, assigned_pcie, hand, nmiss, any_ok, keep_going, evicted;
    if (threadIdx.x == 0) {
        epoch         = m.ctl[0];
        assigned      = 0u;
        assigned_pcie = 0u;
        evicted       = 0u;
        hand          = m.ctl[1];
        nmiss         = min(m.ctl[2], m.slots);
        any_ok        = 0u;
        keep_going    = (nmiss > 0u && m.slots > 0u) ? 1u : 0u;
    }
    __syncthreads();
    if (keep_going == 0u) {
        if (threadIdx.x == 0) {
            m.ctl[4] = 0u;
            m.ctl[2] = 0u;
        }
        __syncthreads();
        kv_tier_record_prev_stage_and_stats_impl(tm, 0u, 0u, 0u);
        kv_tier_publish_ahead_mirror_impl(tm);
        return;
    }

    const uint32_t K_req = max(1u, min(tm.imp_lookahead, 8u));
    const uint32_t K_eff = (m.slots >= K_req) ? K_req : 1u;
    const uint32_t lanes = max(1u, min(uint32_t(blockDim.x), m.slots / K_eff));
    const uint32_t step  = lanes * K_eff; // strictly <= m.slots => disjoint per iteration
    uint32_t scanned     = 0u;
    const uint32_t max_scan = 4u * m.slots + step;

    while (keep_going != 0u) {
        int      best_slot  = -1;
        uint32_t best_score = 0xFFFFFFFFu;
        bool     saw_ok     = false;

        if (threadIdx.x < lanes) {
            const uint32_t win_base = hand + scanned + threadIdx.x * K_eff;
            for (uint32_t j = 0; j < K_eff; ++j) {
                const uint32_t s = (win_base + j) % m.slots;
                if (!kv_tier_victim_ok(tm, s, epoch)) {
                    continue;
                }
                saw_ok = true;
                if (m.tags[s] < 0) {
                    best_slot  = int(s);
                    best_score = 0u;
                    break;
                }
                if (m.ref[s] != 0) {
                    m.ref[s] = 0;
                    if (tm.imp16 != nullptr) {
                        tm.imp16[s] = (tm.imp16[s] * 7u) >> 3;
                    }
                    continue;
                }
                const uint32_t sc = 1u + (tm.imp16 != nullptr ? tm.imp16[s] : 0u);
                if (sc < best_score) {
                    best_score = sc;
                    best_slot  = int(s);
                }
            }
            if (saw_ok) {
                atomicOr(&any_ok, 1u);
            }
            if (best_slot >= 0) {
                const uint32_t item = atomicAdd(&assigned, 1u);
                if (item < nmiss) {
                    const uint32_t s   = uint32_t(best_slot);
                    const int      old = m.tags[s];
                    if (old >= 0) {
                        m.table[old] = -1;
                        if (tm.prob.n > 0u) {
                            const uint32_t e = atomicAdd(&evicted, 1u);
                            if (e < tm.prob.n) {
                                tm.prob.ev_unit[e] = old;
                                tm.prob.ev_slot[e] = int(s);
                            }
                        }
                    } else {
                        atomicAdd(m.ctl + 5, 1u);
                    }
                    const int unit   = m.miss_page[item];
                    const int src_st = m.miss_slot[item];
                    m.tags[s]         = unit;
                    m.stamp[s]        = epoch;
                    m.ref[s]          = 1;
                    if (src_st >= 0 && src_st < KV_TIER_SRC_PROBATION - 1 && s < 0x100000u) {
                        m.miss_slot[item] = int(s) | ((src_st + 1) << 20);
                    } else {
                        m.miss_slot[item] = int(s);
                        atomicAdd(&assigned_pcie, 1u);
                    }
                    m.table[unit]     = int(s);
                    if (tm.pf_slot_epoch != nullptr) {
                        tm.pf_slot_epoch[s] = 0u;
                    }
                    if (tm.imp16 != nullptr) {
                        const uint32_t sc = (tm.unit_imp != nullptr && tm.unit_imp[unit] > 0u)
                                ? uint32_t(tm.unit_imp[unit]) : 16384u;
                        tm.imp16[s] = sc;
                    }
                }
            }
        }
        const uint32_t prev_lap = scanned / m.slots;
        scanned += step;
        const bool lap_done = (scanned / m.slots != prev_lap);
        __syncthreads();
        if (threadIdx.x == 0) {
            const bool dry = lap_done && (any_ok == 0u);
            if (lap_done) {
                any_ok = 0u;
            }
            keep_going = (!dry && assigned < nmiss && scanned < max_scan) ? 1u : 0u;
        }
        __syncthreads();
    }

    const uint32_t got = min(assigned, nmiss);
    for (uint32_t i = got + threadIdx.x; i < nmiss; i += blockDim.x) {
        kv_tier_route_to_stage(tm, m.miss_page[i]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        m.ctl[1] = (hand + scanned) % m.slots;
        m.ctl[4] = got;
        m.ctl[2] = 0u;
        auto * c = reinterpret_cast<unsigned long long *>(m.ctl + 8);
        c[0] += got;
        c[2] += 1ULL;
    }
    __syncthreads();
    kv_tier_record_prev_stage_and_stats_impl(tm, got, min(assigned_pcie, got), evicted);
    // R5-H4 + R5-B2: Publish filtered staged list to zero-copy mapped host mirror & bump assign_done!
    kv_tier_publish_ahead_mirror_impl(tm);
}

// ============================================================================
// Predictive Look-Ahead KV Fetch-Ahead Kernels (GGML_OP_LSA_PREFETCH, Stage 3)
// ============================================================================

static __device__ __forceinline__ bool kv_tier_j3_victim_ok(
        const ggml_cuda_tiered_map & tm, uint32_t slot, uint32_t own_ep, uint32_t pf_ep, int protect_prev) {
    const auto & m = tm.base;
    const int tag = m.tags[slot];
    if (tag < 0) {
        return true;
    }
    if (uint32_t(tag) < tm.sink_units) {
        return false;
    }
    const uint32_t st = m.stamp[slot];
    if (st == pf_ep) {
        return false; // never evict a slot already touched/prefetched for the upcoming resolve
    }
    if (protect_prev != 0) {
        const uint32_t win = max(1u, m.protect);
        if (own_ep != 0u && st <= own_ep && (own_ep - st) < win) {
            return false; // GGML_LSA_PREFETCH_PROTECT_PREV: keep prior own-pick slots intact
        }
    } else if (m.protect > 1u && own_ep != 0u && st <= own_ep && (own_ep - st) + 1u < m.protect) {
        return false;
    }
    return true;
}

// Prefetch CLOCK assignment kernel on b->pf_stream: assigns hot VRAM slots to predicted misses
// without touching own-resolve epoch or staging, and tags assigned slots with pf_slot_epoch = pf_ep.
static __global__ void kv_tier_j3_assign_kernel(
        const ggml_cuda_tiered_map * d_tm, int protect_prev, uint32_t max_pf) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const auto & m = tm.base;
    __shared__ uint32_t own_ep, pf_ep, assigned, hand, nmiss, any_ok, keep_going;
    if (threadIdx.x == 0) {
        own_ep     = m.ctl[0];
        pf_ep      = (own_ep + 1u == 0u) ? 1u : (own_ep + 1u);
        assigned   = 0u;
        hand       = m.ctl[1];
        nmiss      = min(m.ctl[2], min(max_pf, m.slots));
        any_ok     = 0u;
        keep_going = (nmiss > 0u && m.slots > 0u) ? 1u : 0u;
    }
    __syncthreads();
    if (keep_going == 0u) {
        if (threadIdx.x == 0) {
            m.ctl[4] = 0u;
            m.ctl[2] = 0u;
            if (tm.pf_stats != nullptr && tm.pf_stats_host != nullptr) {
                for (int i = 0; i < KV_TIER_PF_STAT_WORDS; ++i) {
                    tm.pf_stats_host[i] = tm.pf_stats[i];
                }
                __threadfence_system();
            }
        }
        return;
    }

    const uint32_t K_req = max(1u, min(tm.imp_lookahead, 8u));
    const uint32_t K_eff = (m.slots >= K_req) ? K_req : 1u;
    const uint32_t lanes = max(1u, min(uint32_t(blockDim.x), m.slots / K_eff));
    const uint32_t step  = lanes * K_eff;
    uint32_t scanned     = 0u;
    const uint32_t max_scan = 4u * m.slots + step;

    while (keep_going != 0u) {
        int      best_slot  = -1;
        uint32_t best_score = 0xFFFFFFFFu;
        bool     saw_ok     = false;

        if (threadIdx.x < lanes) {
            const uint32_t win_base = hand + scanned + threadIdx.x * K_eff;
            for (uint32_t j = 0; j < K_eff; ++j) {
                const uint32_t s = (win_base + j) % m.slots;
                if (!kv_tier_j3_victim_ok(tm, s, own_ep, pf_ep, protect_prev)) {
                    continue;
                }
                saw_ok = true;
                if (m.tags[s] < 0) {
                    best_slot  = int(s);
                    best_score = 0u;
                    break;
                }
                if (m.ref[s] != 0) {
                    m.ref[s] = 0;
                    if (tm.imp16 != nullptr) {
                        tm.imp16[s] = (tm.imp16[s] * 7u) >> 3;
                    }
                    continue;
                }
                const uint32_t sc = 1u + (tm.imp16 != nullptr ? tm.imp16[s] : 0u);
                if (sc < best_score) {
                    best_score = sc;
                    best_slot  = int(s);
                }
            }
            if (saw_ok) {
                atomicOr(&any_ok, 1u);
            }
            if (best_slot >= 0) {
                const uint32_t item = atomicAdd(&assigned, 1u);
                if (item < nmiss) {
                    const uint32_t s   = uint32_t(best_slot);
                    const int      old = m.tags[s];
                    if (old >= 0) {
                        m.table[old] = -1;
                    } else {
                        atomicAdd(m.ctl + 5, 1u);
                    }
                    const int unit = m.miss_page[item];
                    m.tags[s]         = unit;
                    m.stamp[s]        = pf_ep;
                    m.ref[s]          = 1;
                    m.miss_slot[item] = int(s);
                    m.table[unit]     = int(s);
                    if (tm.pf_slot_epoch != nullptr) {
                        tm.pf_slot_epoch[s] = pf_ep;
                    }
                    if (tm.imp16 != nullptr) {
                        const uint32_t sc = (tm.unit_imp != nullptr && tm.unit_imp[unit] > 0u)
                                ? uint32_t(tm.unit_imp[unit]) : 16384u;
                        tm.imp16[s] = sc;
                    }
                }
            }
        }
        const uint32_t prev_lap = scanned / m.slots;
        scanned += step;
        const bool lap_done = (scanned / m.slots != prev_lap);
        __syncthreads();
        if (threadIdx.x == 0) {
            const bool dry = lap_done && (any_ok == 0u);
            if (lap_done) {
                any_ok = 0u;
            }
            keep_going = (!dry && assigned < nmiss && scanned < max_scan) ? 1u : 0u;
        }
        __syncthreads();
    }

    const uint32_t got = min(assigned, nmiss);
    for (uint32_t i = got + threadIdx.x; i < nmiss; i += blockDim.x) {
        const int u = m.miss_page[i];
        if (u >= 0) {
            m.table[u] = -1;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        m.ctl[1] = (hand + scanned) % m.slots;
        m.ctl[4] = got;
        m.ctl[2] = 0u;
        if (tm.pf_stats != nullptr) {
            tm.pf_stats[1] += uint64_t(got); // pf_assigned
            if (tm.pf_stats_host != nullptr) {
                for (int i = 0; i < KV_TIER_PF_STAT_WORDS; ++i) {
                    tm.pf_stats_host[i] = tm.pf_stats[i];
                }
                __threadfence_system();
            }
        }
    }
}

static __global__ void kv_tier_copy_assigned_kernel(const ggml_cuda_tiered_map * d_tm) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const uint32_t n_hot = tm.base.ctl[4];
    for (uint32_t i = blockIdx.x; i < n_hot; i += gridDim.x) {
        const int packed   = tm.base.miss_slot[i];
        const int dst_slot = packed & 0xFFFFF;
        const int src_st   = (packed >> 20) - 1;
        if (src_st == KV_TIER_SRC_PROBATION - 1) {
            kv_tier_copy_slot_impl(tm, tm.prob.data, tm.prob.map[tm.base.miss_page[i]] - 1, tm.base.card, dst_slot, int(blockIdx.y));
        } else if (src_st >= 0 && tm.base.stage != nullptr) {
            kv_tier_copy_slot_impl(tm, tm.base.stage, src_st, tm.base.card, dst_slot, int(blockIdx.y));
        } else {
            kv_tier_copy_unit_impl(tm, tm.base.miss_page[i], tm.base.card, dst_slot, int(blockIdx.y));
        }
    }
}

// Unified top-K look-ahead selector on b->pf_stream (supports both zero-eviction stage-backed mode
// `to_stage=1` and bounded direct-to-card fallback `to_stage=0` when a tight card has stage_n==0):
//   - to_stage=1: clears prior resolve's stage mappings back to -1 (never evicts any hot m.card slot!),
//     publishes k <= cap cold misses into m.stage_page[0..k), m.table[u] = -3 - j, m.stage_ctl[6] = k.
//   - to_stage=0: publishes k <= cap cold misses into m.miss_page[0..k), m.table[u] = -2, m.ctl[2] = k,
//     for subsequent kv_tier_j3_assign_kernel(..., cap) + kv_tier_copy_assigned_kernel.
//   - Priority 1 (use_prev && to_stage): cold 1-hit staged misses from tm.ahead_snap_gen[0..stage_ctl[7]).
//   - Priority 2 (units != nullptr):
//       * target_ku > 0 (continuous strip scores): 256-bin dual histogram (all valid units vs cold units)
//         finds exact top-`target_ku` threshold, then selects up to remaining `cap` highest-scoring cold misses.
//       * target_ku == 0 (binary 0/1 mask): selects up to remaining `cap` cold predicted units ranked by unit_imp.
//   - xl_k > 0 (LLAMA_LSA_J3_XLAYER): units are the scores of the strips an earlier layer picked, all others <= -1e30.
//     The cap leaves room for the expected demand + xl_safety, and only strips above the score margin are taken.
static __global__ void kv_tier_j3_stage_select_kernel(
        const ggml_cuda_tiered_map * d_tm, const int32_t * desc,
        const float * units, int64_t nunits, int nrows, int pred_unit_cells,
        int use_prev, int target_ku, uint32_t max_pf, int to_stage,
        uint32_t xl_k, uint32_t xl_safety, float xl_margin) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const auto & m = tm.base;
    const bool st_mode = (to_stage != 0);
    if (st_mode && (!m.stage || !m.stage_ctl || !m.stage_page || m.stage_n < 2u)) {
        return;
    }

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_cold_hist[256];
    __shared__ float    s_warp_min[8];
    __shared__ float    s_warp_max[8];
    __shared__ uint32_t s_out_n;
    __shared__ uint32_t s_cut_bin;
    __shared__ float    s_min_val;
    __shared__ float    s_inv_span;

    const uint32_t P           = max(1u, m.group / m.cells);
    const uint32_t total_units = m.records * P;
    const uint32_t cap         = xl_k > 0u
            ? min(ggml_kv_tier_xlayer_k(xl_k, m.stage_n, ggml_kv_tier_expected_demand(m.stage_ctl[4], m.stage_ctl[5] != 0u, m.stage_n), xl_safety),
                    KV_TIER_PF_STAGE_MAX_CAP)
            : st_mode
            ? min(max_pf, min(m.stage_n / 2u, KV_TIER_PF_STAGE_MAX_CAP))
            : min(max_pf, min(m.slots, KV_TIER_PF_STAGE_MAX_CAP));

    if (st_mode) {
        // 1. Clear stale stage table mappings from this layer's prior own resolve (and any prior unconsumed prefetch).
        const uint32_t old_n = min(m.stage_ctl[0], m.stage_n);
        for (uint32_t i = threadIdx.x; i < old_n; i += blockDim.x) {
            const int u = m.stage_page[i];
            if (u >= 0 && uint32_t(u) < total_units && m.table[u] == -3 - int(i)) {
                m.table[u] = -1;
            }
        }
        if (threadIdx.x == 0) {
            m.stage_ctl[0] = 0u;
            m.stage_ctl[1] = 0u;
            m.stage_ctl[6] = 0u;
            s_out_n        = 0u;
            const uint32_t unresolved = m.stage_ctl[8];
            m.stage_ctl[8] = 0u;
            if (tm.pf_stats != nullptr) {
                tm.pf_stats[0]  += 1ULL; // pf_calls
                tm.pf_stats[16] += uint64_t(unresolved); // the target never read this prefetch
            }
        }
    } else {
        if (threadIdx.x == 0) {
            m.ctl[2] = 0u;
            m.ctl[4] = 0u;
            s_out_n  = 0u;
            if (tm.pf_stats != nullptr) {
                tm.pf_stats[0] += 1ULL; // pf_calls
            }
        }
    }
    __syncthreads();

    if (cap == 0u) {
        if (threadIdx.x == 0 && tm.pf_stats != nullptr && tm.pf_stats_host != nullptr) {
            for (int i = 0; i < KV_TIER_PF_STAT_WORDS; ++i) {
                tm.pf_stats_host[i] = tm.pf_stats[i];
            }
            __threadfence_system();
        }
        return;
    }

    // 2. Priority 1 (zero-compute): cold 1-hit staged misses from the immediately prior own resolve.
    if (st_mode && use_prev != 0 && tm.ahead_snap_gen != nullptr) {
        const uint32_t prev_n = min(m.stage_ctl[7], m.stage_n);
        if (prev_n > 0u) {
            if (threadIdx.x < 16u) {
                s_cold_hist[threadIdx.x] = 0u;
            }
            __syncthreads();
            for (uint32_t i = threadIdx.x; i < prev_n; i += blockDim.x) {
                const uint32_t u = tm.ahead_snap_gen[i];
                if (u < tm.sink_units || u >= total_units) {
                    continue;
                }
                const uint32_t rec = u / P;
                if (rec >= m.records || (tm.evac_valid != nullptr && tm.evac_valid[rec] == 0u)) {
                    continue;
                }
                if (m.table[u] == -1) {
                    const uint32_t b = (tm.unit_imp != nullptr) ? (uint32_t(tm.unit_imp[u]) >> 12) : 8u;
                    atomicAdd(s_cold_hist + (b & 15u), 1u);
                }
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                uint32_t acc = 0u;
                uint32_t cb  = 0u;
                for (int b = 15; b >= 0; --b) {
                    acc += s_cold_hist[b];
                    if (acc >= cap) {
                        cb = uint32_t(b);
                        break;
                    }
                }
                s_cut_bin = cb;
            }
            __syncthreads();
            const uint32_t cb = s_cut_bin;
            for (int pass = 0; pass < 2; ++pass) {
                if (s_out_n >= cap) {
                    break;
                }
                for (uint32_t i = threadIdx.x; i < prev_n; i += blockDim.x) {
                    const uint32_t u = tm.ahead_snap_gen[i];
                    if (u < tm.sink_units || u >= total_units) {
                        continue;
                    }
                    const uint32_t rec = u / P;
                    if (rec >= m.records || (tm.evac_valid != nullptr && tm.evac_valid[rec] == 0u)) {
                        continue;
                    }
                    const uint32_t b = (tm.unit_imp != nullptr) ? (uint32_t(tm.unit_imp[u]) >> 12) : 8u;
                    const bool match = (pass == 0) ? (b > cb) : (b == cb);
                    if (!match || m.table[u] != -1) {
                        continue;
                    }
                    if (atomicCAS(m.table + u, -1, -2) == -1) {
                        const uint32_t j = atomicAdd(&s_out_n, 1u);
                        if (j < cap) {
                            m.stage_page[j] = int32_t(u);
                            m.table[u]      = -3 - int(j);
                        } else {
                            m.table[u] = -1;
                        }
                    }
                }
                __syncthreads();
            }
            if (threadIdx.x == 0 && s_out_n > cap) {
                s_out_n = cap;
            }
            __syncthreads();
        }
    }

    // 3. Priority 2 (query-based prediction): continuous score histogram (target_ku > 0) or binary mask (target_ku == 0).
    if (units != nullptr && nunits > 0 && nrows > 0 && pred_unit_cells > 0 && s_out_n < cap && desc != nullptr) {
        const int S     = desc[GGML_SJKVARN_DESC_S];
        const int B_old = desc[GGML_SJKVARN_DESC_B_OLD];
        const int G     = desc[GGML_SJKVARN_DESC_G];
        const int ng    = (G == int(m.group) && B_old > S) ? ((B_old - S) / G) : 0;
        const uint32_t n_cand = uint32_t(ng) * P;
        const uint32_t rem    = cap - s_out_n;
        const bool paged      = desc[GGML_SJKVARN_DESC_TABLE] != 0;

        if (n_cand > 0u && rem > 0u) {
            if (target_ku > 0) {
                // Continuous strip-score 256-bin dual histogram (all valid units vs cold units).
                float lmin =  1.0e30f;
                float lmax = -1.0e30f;
                for (uint32_t idx = threadIdx.x; idx < n_cand; idx += blockDim.x) {
                    const int g   = int(idx / P);
                    const int sl  = int(idx % P);
                    const int rec = paged ? desc[GGML_SJKVARN_DESC_N_ENTRIES + g] : g;
                    if (rec < 0 || uint32_t(rec) >= m.records) {
                        continue;
                    }
                    const uint32_t u = uint32_t(rec) * P + uint32_t(sl);
                    if (u < tm.sink_units || u >= total_units) {
                        continue;
                    }
                    const int64_t c0 = int64_t(S) + int64_t(g) * G + int64_t(sl) * int(m.cells);
                    const int64_t u0 = c0 / pred_unit_cells;
                    const int64_t u1 = min(nunits - 1, (c0 + int(m.cells) - 1) / pred_unit_cells);
                    float sc = -1.0e30f;
                    for (int r = 0; r < nrows; ++r) {
                        const float * row = units + int64_t(r) * nunits;
                        for (int64_t uu = u0; uu <= u1; ++uu) {
                            const float v = row[uu];
                            if (isfinite(v) && v > sc) {
                                sc = v;
                            }
                        }
                    }
                    if (sc > -1.0e29f) {
                        lmin = fminf(lmin, sc);
                        lmax = fmaxf(lmax, sc);
                    }
                }
                // Warp-reduce min/max across 8 warps (256 threads).
                for (int off = 16; off > 0; off >>= 1) {
                    lmin = fminf(lmin, __shfl_down_sync(0xFFFFFFFFu, lmin, off));
                    lmax = fmaxf(lmax, __shfl_down_sync(0xFFFFFFFFu, lmax, off));
                }
                const int lane = int(threadIdx.x & 31u);
                const int warp = int(threadIdx.x >> 5);
                if (lane == 0) {
                    s_warp_min[warp] = lmin;
                    s_warp_max[warp] = lmax;
                }
                s_hist[threadIdx.x]      = 0u;
                s_cold_hist[threadIdx.x] = 0u;
                __syncthreads();
                if (threadIdx.x == 0) {
                    float gmin =  1.0e30f;
                    float gmax = -1.0e30f;
                    for (int w = 0; w < 8; ++w) {
                        gmin = fminf(gmin, s_warp_min[w]);
                        gmax = fmaxf(gmax, s_warp_max[w]);
                    }
                    s_min_val  = gmin;
                    s_inv_span = (gmax > gmin + 1.0e-6f) ? (255.0f / (gmax - gmin)) : 0.0f;
                }
                __syncthreads();

                const float fmin_v = s_min_val;
                const float finv_s = s_inv_span;
                if (fmin_v < 1.0e29f) {
                    for (uint32_t idx = threadIdx.x; idx < n_cand; idx += blockDim.x) {
                        const int g   = int(idx / P);
                        const int sl  = int(idx % P);
                        const int rec = paged ? desc[GGML_SJKVARN_DESC_N_ENTRIES + g] : g;
                        if (rec < 0 || uint32_t(rec) >= m.records) {
                            continue;
                        }
                        const uint32_t u = uint32_t(rec) * P + uint32_t(sl);
                        if (u < tm.sink_units || u >= total_units) {
                            continue;
                        }
                        const int64_t c0 = int64_t(S) + int64_t(g) * G + int64_t(sl) * int(m.cells);
                        const int64_t u0 = c0 / pred_unit_cells;
                        const int64_t u1 = min(nunits - 1, (c0 + int(m.cells) - 1) / pred_unit_cells);
                        float sc = -1.0e30f;
                        for (int r = 0; r < nrows; ++r) {
                            const float * row = units + int64_t(r) * nunits;
                            for (int64_t uu = u0; uu <= u1; ++uu) {
                                const float v = row[uu];
                                if (isfinite(v) && v > sc) {
                                    sc = v;
                                }
                            }
                        }
                        if (sc > -1.0e29f) {
                            const uint32_t bin = (finv_s > 0.0f)
                                    ? min(255u, uint32_t(fmaxf(0.0f, (sc - fmin_v) * finv_s)))
                                    : 255u;
                            atomicAdd(s_hist + bin, 1u);
                            if (m.table[u] == -1 && (tm.evac_valid == nullptr || tm.evac_valid[rec] != 0u)) {
                                atomicAdd(s_cold_hist + bin, 1u);
                            }
                        }
                    }
                    __syncthreads();
                    if (threadIdx.x == 0) {
                        uint32_t tot = 0u;
                        uint32_t thr = 0u;
                        for (int b = 255; b >= 0 && xl_k == 0u; --b) {
                            tot += s_hist[b];
                            if (tot >= uint32_t(target_ku)) {
                                thr = uint32_t(b);
                                break;
                            }
                        }
                        if (xl_k > 0u) {
                            thr = ggml_kv_tier_margin_bin(xl_margin, finv_s > 0.0f);
                        }
                        uint32_t ctot = 0u;
                        uint32_t ccut = thr;
                        for (int b = 255; b >= int(thr); --b) {
                            ctot += s_cold_hist[b];
                            if (ctot >= rem) {
                                ccut = uint32_t(b);
                                break;
                            }
                        }
                        s_cut_bin = (ctot > 0u) ? ccut : 256u; // 256 = nothing cold above thr
                    }
                    __syncthreads();

                    const uint32_t ccut = s_cut_bin;
                    if (ccut <= 255u) {
                        for (int pass = 0; pass < 2; ++pass) {
                            if (s_out_n >= cap) {
                                break;
                            }
                            for (uint32_t idx = threadIdx.x; idx < n_cand; idx += blockDim.x) {
                                const int g   = int(idx / P);
                                const int sl  = int(idx % P);
                                const int rec = paged ? desc[GGML_SJKVARN_DESC_N_ENTRIES + g] : g;
                                if (rec < 0 || uint32_t(rec) >= m.records) {
                                    continue;
                                }
                                const uint32_t u = uint32_t(rec) * P + uint32_t(sl);
                                if (u < tm.sink_units || u >= total_units || m.table[u] != -1) {
                                    continue;
                                }
                                if (tm.evac_valid != nullptr && tm.evac_valid[rec] == 0u) {
                                    continue;
                                }
                                const int64_t c0 = int64_t(S) + int64_t(g) * G + int64_t(sl) * int(m.cells);
                                const int64_t u0 = c0 / pred_unit_cells;
                                const int64_t u1 = min(nunits - 1, (c0 + int(m.cells) - 1) / pred_unit_cells);
                                float sc = -1.0e30f;
                                for (int r = 0; r < nrows; ++r) {
                                    const float * row = units + int64_t(r) * nunits;
                                    for (int64_t uu = u0; uu <= u1; ++uu) {
                                        const float v = row[uu];
                                        if (isfinite(v) && v > sc) {
                                            sc = v;
                                        }
                                    }
                                }
                                if (sc <= -1.0e29f) {
                                    continue;
                                }
                                const uint32_t bin = (finv_s > 0.0f)
                                        ? min(255u, uint32_t(fmaxf(0.0f, (sc - fmin_v) * finv_s)))
                                        : 255u;
                                const bool match = (pass == 0) ? (bin > ccut) : (bin == ccut);
                                if (!match) {
                                    continue;
                                }
                                if (atomicCAS(m.table + u, -1, -2) == -1) {
                                    const uint32_t j = atomicAdd(&s_out_n, 1u);
                                    if (j < cap) {
                                        if (st_mode) {
                                            m.stage_page[j] = int32_t(u);
                                            m.table[u]      = -3 - int(j);
                                        } else {
                                            m.miss_page[j]  = int32_t(u);
                                        }
                                    } else {
                                        m.table[u] = -1;
                                    }
                                }
                            }
                            __syncthreads();
                        }
                    }
                }
            } else {
                // Binary 0/1 mask mode (e.g., mode=1 pct=100 or unit test [B12]): rank cold misses by unit_imp.
                if (threadIdx.x < 16u) {
                    s_cold_hist[threadIdx.x] = 0u;
                }
                __syncthreads();
                for (uint32_t idx = threadIdx.x; idx < n_cand; idx += blockDim.x) {
                    const int g   = int(idx / P);
                    const int sl  = int(idx % P);
                    const int rec = paged ? desc[GGML_SJKVARN_DESC_N_ENTRIES + g] : g;
                    if (rec < 0 || uint32_t(rec) >= m.records) {
                        continue;
                    }
                    const uint32_t u = uint32_t(rec) * P + uint32_t(sl);
                    if (u < tm.sink_units || u >= total_units || m.table[u] != -1) {
                        continue;
                    }
                    if (tm.evac_valid != nullptr && tm.evac_valid[rec] == 0u) {
                        continue;
                    }
                    const int64_t c0 = int64_t(S) + int64_t(g) * G + int64_t(sl) * int(m.cells);
                    const int64_t u0 = c0 / pred_unit_cells;
                    const int64_t u1 = min(nunits - 1, (c0 + int(m.cells) - 1) / pred_unit_cells);
                    bool live = false;
                    for (int r = 0; r < nrows && !live; ++r) {
                        const float * row = units + int64_t(r) * nunits;
                        for (int64_t uu = u0; uu <= u1; ++uu) {
                            if (row[uu] > 0.5f) {
                                live = true;
                                break;
                            }
                        }
                    }
                    if (live) {
                        const uint32_t b = (tm.unit_imp != nullptr) ? (uint32_t(tm.unit_imp[u]) >> 12) : 8u;
                        atomicAdd(s_cold_hist + (b & 15u), 1u);
                    }
                }
                __syncthreads();
                if (threadIdx.x == 0) {
                    uint32_t acc = 0u;
                    uint32_t cb  = 0u;
                    for (int b = 15; b >= 0; --b) {
                        acc += s_cold_hist[b];
                        if (acc >= rem) {
                            cb = uint32_t(b);
                            break;
                        }
                    }
                    s_cut_bin = (acc > 0u) ? cb : 16u;
                }
                __syncthreads();
                const uint32_t cb = s_cut_bin;
                if (cb < 16u) {
                    for (int pass = 0; pass < 2; ++pass) {
                        if (s_out_n >= cap) {
                            break;
                        }
                        for (uint32_t idx = threadIdx.x; idx < n_cand; idx += blockDim.x) {
                            const int g   = int(idx / P);
                            const int sl  = int(idx % P);
                            const int rec = paged ? desc[GGML_SJKVARN_DESC_N_ENTRIES + g] : g;
                            if (rec < 0 || uint32_t(rec) >= m.records) {
                                continue;
                            }
                            const uint32_t u = uint32_t(rec) * P + uint32_t(sl);
                            if (u < tm.sink_units || u >= total_units || m.table[u] != -1) {
                                continue;
                            }
                            if (tm.evac_valid != nullptr && tm.evac_valid[rec] == 0u) {
                                continue;
                            }
                            const uint32_t b = (tm.unit_imp != nullptr) ? (uint32_t(tm.unit_imp[u]) >> 12) : 8u;
                            const bool match = (pass == 0) ? (b > cb) : (b == cb);
                            if (!match) {
                                continue;
                            }
                            const int64_t c0 = int64_t(S) + int64_t(g) * G + int64_t(sl) * int(m.cells);
                            const int64_t u0 = c0 / pred_unit_cells;
                            const int64_t u1 = min(nunits - 1, (c0 + int(m.cells) - 1) / pred_unit_cells);
                            bool live = false;
                            for (int r = 0; r < nrows && !live; ++r) {
                                const float * row = units + int64_t(r) * nunits;
                                for (int64_t uu = u0; uu <= u1; ++uu) {
                                    if (row[uu] > 0.5f) {
                                        live = true;
                                        break;
                                    }
                                }
                            }
                            if (live && atomicCAS(m.table + u, -1, -2) == -1) {
                                const uint32_t j = atomicAdd(&s_out_n, 1u);
                                if (j < cap) {
                                    if (st_mode) {
                                        m.stage_page[j] = int32_t(u);
                                        m.table[u]      = -3 - int(j);
                                    } else {
                                        m.miss_page[j]  = int32_t(u);
                                    }
                                } else {
                                    m.table[u] = -1;
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
            }
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        s_cut_bin = 0u;
    }
    __syncthreads();
    if (st_mode && tm.prob.n > 0u) {
        for (uint32_t i = threadIdx.x; i < min(s_out_n, cap); i += blockDim.x) {
            if (kv_tier_probation_find_unit(tm, m.stage_page[i]) >= 0) {
                atomicAdd(&s_cut_bin, 1u);
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        const uint32_t k = min(s_out_n, cap);
        if (st_mode) {
            m.stage_ctl[0] = k;
            m.stage_ctl[1] = k;
            m.stage_ctl[6] = k;
            m.stage_ctl[8] = xl_k > 0u ? k : 0u;
            if (tm.pf_stats != nullptr) {
                tm.pf_stats[14] += xl_k > 0u ? uint64_t(k) : 0ULL;
                tm.pf_stats[1]  += uint64_t(k); // pf_assigned
                tm.pf_stats[13] += uint64_t(s_cut_bin); // pf_from_probation
                if (tm.pf_stats_host != nullptr) {
                    for (int i = 0; i < KV_TIER_PF_STAT_WORDS; ++i) {
                        tm.pf_stats_host[i] = tm.pf_stats[i];
                    }
                    __threadfence_system();
                }
            }
        } else {
            m.ctl[2] = k;
        }
    }
}

static __global__ void kv_tier_copy_pf_stage_kernel(const ggml_cuda_tiered_map * d_tm) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const auto & m = tm.base;
    if (!m.stage || !m.stage_ctl || !m.stage_page || m.stage_n == 0) {
        return;
    }
    const uint32_t k = min(m.stage_ctl[6], m.stage_n);
    for (uint32_t i = blockIdx.x; i < k; i += gridDim.x) {
        kv_tier_copy_unit_ahead_impl(tm, m.stage_page[i], m.stage, int(i), int(blockIdx.y));
    }
}

static __global__ void kv_tier_copy_staged_kernel(const ggml_cuda_tiered_map * d_tm) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const auto & m = tm.base;
    if (!m.stage || !m.stage_ctl || !m.stage_page || m.stage_n == 0) {
        return;
    }
    const uint32_t n_st      = min(m.stage_ctl[0], m.stage_n);
    const uint32_t start_idx = min(m.stage_ctl[1], n_st);
    for (uint32_t i = start_idx + blockIdx.x; i < n_st; i += gridDim.x) {
        const int u = m.stage_page[i];
        if (tm.prob.n > 0u && tm.stage_hit != nullptr && tm.stage_hit[i] == KV_TIER_HIT_PROBATION) {
            kv_tier_copy_slot_impl(tm, tm.prob.data, tm.prob.map[u] - 1, m.stage, int(i), int(blockIdx.y));
        } else {
            kv_tier_copy_unit_impl(tm, u, m.stage, int(i), int(blockIdx.y));
        }
    }
}

// ============================================================================
// Chunked 64 MiB Pinned Host Allocator (with UVA verification + cudaHostAlloc fallback)
// ============================================================================

static void kv_tier_free_host_master(kv_tier_buffer * b) {
    if (!b->host_cpu) {
        return;
    }
    ggml_cuda_set_device(b->device);
    if (b->chunked_pin) {
        for (const auto & ch : b->host_chunks) {
            (void) cudaHostUnregister(ch.first);
        }
        b->host_chunks.clear();
#if defined(__linux__)
        munmap(b->host_cpu, b->host_bytes);
#elif defined(_WIN32)
        VirtualFree(b->host_cpu, 0, MEM_RELEASE);
#endif
    } else {
        CUDA_CHECK(cudaFreeHost(b->host_cpu));
    }
    b->host_cpu    = nullptr;
    b->host_dev    = nullptr;
    b->host_bytes  = 0;
    b->chunked_pin = false;
}

static bool kv_tier_alloc_host_master(kv_tier_buffer * b, size_t total_bytes) {
    if (total_bytes == 0) {
        return true;
    }
    ggml_cuda_set_device(b->device);
    b->host_bytes  = total_bytes;
    b->chunked_pin = false;
    b->host_chunks.clear();

#if defined(__linux__) || defined(_WIN32)
#    if defined(__linux__)
    void * raw = mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    const bool alloc_ok = (raw != MAP_FAILED);
#    else
    void * raw = VirtualAlloc(nullptr, total_bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    const bool alloc_ok = (raw != nullptr);
#    endif
    if (alloc_ok) {
        char * base = static_cast<char *>(raw);
        char * dev_base = nullptr;
        bool ok = true;
        for (size_t off = 0; off < total_bytes; off += KV_TIER_HOST_CHUNK) {
            const size_t len = std::min(KV_TIER_HOST_CHUNK, total_bytes - off);
            const cudaError_t reg_err = cudaHostRegister(base + off, len, cudaHostRegisterMapped | cudaHostRegisterPortable);
            if (reg_err != cudaSuccess) {
                (void) cudaGetLastError();
                ok = false;
                break;
            }
            b->host_chunks.push_back({ base + off, len });
            void * dev_chunk = nullptr;
            const cudaError_t ptr_err = cudaHostGetDevicePointer(&dev_chunk, base + off, 0);
            if (ptr_err != cudaSuccess || dev_chunk == nullptr) {
                (void) cudaGetLastError();
                ok = false;
                break;
            }
            if (off == 0) {
                dev_base = static_cast<char *>(dev_chunk);
            } else if (static_cast<char *>(dev_chunk) != dev_base + off) {
                ok = false;
                break;
            }
        }
        if (ok && dev_base != nullptr) {
            b->host_cpu    = base;
            b->host_dev    = dev_base;
            b->chunked_pin = true;
            return true;
        }
        for (const auto & ch : b->host_chunks) {
            (void) cudaHostUnregister(ch.first);
        }
        b->host_chunks.clear();
#    if defined(__linux__)
        munmap(raw, total_bytes);
#    else
        VirtualFree(raw, 0, MEM_RELEASE);
#    endif
    }
#endif

    void * pinned = nullptr;
    const cudaError_t err = cudaHostAlloc(&pinned, total_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (err != cudaSuccess || pinned == nullptr) {
        (void) cudaGetLastError();
        GGML_LOG_ERROR("%s: pinned host allocation of %.1f MiB failed: %s\n",
                __func__, double(total_bytes) / (1024.0 * 1024.0), cudaGetErrorString(err));
        b->host_bytes = 0;
        return false;
    }
    void * dev_ptr = nullptr;
    if (cudaHostGetDevicePointer(&dev_ptr, pinned, 0) != cudaSuccess || dev_ptr == nullptr) {
        (void) cudaGetLastError();
        (void) cudaFreeHost(pinned);
        b->host_bytes = 0;
        return false;
    }
    b->host_cpu    = static_cast<char *>(pinned);
    b->host_dev    = static_cast<const char *>(dev_ptr);
    b->chunked_pin = false;
    return true;
}

static void kv_tier_count_dma(const kv_tier_buffer * b, size_t bytes, cudaMemcpyKind kind) {
    if (b && kind == cudaMemcpyHostToDevice) {
        b->h2d_dma_bytes.fetch_add(bytes, std::memory_order_relaxed);
    } else if (b && kind == cudaMemcpyDeviceToHost) {
        b->d2h_dma_bytes.fetch_add(bytes, std::memory_order_relaxed);
    }
}

// Split any host<->device DMA copy touching `b->host_cpu` at KV_TIER_HOST_CHUNK (64 MiB)
// boundaries when `b->chunked_pin` is active: CUDA's cudaMemcpy/cudaMemcpyAsync rejects
// transfers that span across distinct cudaHostRegister() regions with cudaErrorInvalidValue.
static void kv_tier_memcpy_host_chunked_async(
        const kv_tier_buffer * b, void * dst, const void * src, size_t bytes,
        cudaMemcpyKind kind, cudaStream_t stream) {
    if (bytes == 0) {
        return;
    }
    kv_tier_count_dma(b, bytes, kind);
    if (!b || !b->chunked_pin || !b->host_cpu || b->host_bytes == 0 ||
            (kind != cudaMemcpyDeviceToHost && kind != cudaMemcpyHostToDevice)) {
        CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, kind, stream));
        return;
    }
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(b->host_cpu);
    const uintptr_t host_addr = reinterpret_cast<uintptr_t>(kind == cudaMemcpyDeviceToHost ? dst : src);
    if (host_addr < base_addr || host_addr - base_addr >= b->host_bytes) {
        CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, kind, stream));
        return;
    }
    size_t host_off = size_t(host_addr - base_addr);
    char       * cur_dst = static_cast<char *>(dst);
    const char * cur_src = static_cast<const char *>(src);
    size_t rem = bytes;
    while (rem > 0) {
        const size_t chunk_rem = KV_TIER_HOST_CHUNK - (host_off % KV_TIER_HOST_CHUNK);
        const size_t step = std::min(rem, chunk_rem);
        CUDA_CHECK(cudaMemcpyAsync(cur_dst, cur_src, step, kind, stream));
        cur_dst  += step;
        cur_src  += step;
        host_off += step;
        rem      -= step;
    }
}

static void kv_tier_memcpy_host_chunked_sync(
        const kv_tier_buffer * b, void * dst, const void * src, size_t bytes,
        cudaMemcpyKind kind) {
    if (bytes == 0) {
        return;
    }
    kv_tier_count_dma(b, bytes, kind);
    if (!b || !b->chunked_pin || !b->host_cpu || b->host_bytes == 0 ||
            (kind != cudaMemcpyDeviceToHost && kind != cudaMemcpyHostToDevice)) {
        CUDA_CHECK(cudaMemcpy(dst, src, bytes, kind));
        return;
    }
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(b->host_cpu);
    const uintptr_t host_addr = reinterpret_cast<uintptr_t>(kind == cudaMemcpyDeviceToHost ? dst : src);
    if (host_addr < base_addr || host_addr - base_addr >= b->host_bytes) {
        CUDA_CHECK(cudaMemcpy(dst, src, bytes, kind));
        return;
    }
    size_t host_off = size_t(host_addr - base_addr);
    char       * cur_dst = static_cast<char *>(dst);
    const char * cur_src = static_cast<const char *>(src);
    size_t rem = bytes;
    while (rem > 0) {
        const size_t chunk_rem = KV_TIER_HOST_CHUNK - (host_off % KV_TIER_HOST_CHUNK);
        const size_t step = std::min(rem, chunk_rem);
        CUDA_CHECK(cudaMemcpy(cur_dst, cur_src, step, kind));
        cur_dst  += step;
        cur_src  += step;
        host_off += step;
        rem      -= step;
    }
}

// Carve one layer's GPU residency metadata from `base` (nullptr = compute size only). 256-byte aligned.
// Bytes of per-record metadata a layer needs for `records` records.
static size_t kv_tier_meta_rec_bytes(const ggml_kv_tier_spec & spec, uint32_t records) {
    return size_t(records) * spec.heads_local * spec.meta_head_bytes;
}

// The per-record metadata is read by record index only for records that have been written (the physical record
// high-water), so it is sized to that high-water and grown with it, instead of being allocated for every record the
// context could hold: on a 24 GB card with a 2 x 1M Qwen4 context that is 478 MiB the Stage 2 cutover could never
// find, and the tier refused to spill to host RAM at all. Growth is geometric (x1.5, 256-record steps), so it is
// rare; it waits for the device to go idle before the old buffer is freed, and refreshes the device-side map copy.
static bool kv_tier_meta_reserve(kv_tier_buffer * b, uint32_t need_records) {
    const ggml_kv_tier_spec & spec = b->type->spec;
    if (spec.meta_head_bytes == 0) {
        return true;
    }
    bool grow = false;
    for (auto & e : b->tensors) {
        if (std::min(need_records, e->records) > e->meta_cap) { grow = true; break; }
    }
    if (!grow) {
        return true;
    }
    // TEST-ONLY (off unless set): GGML_KV_TIER_TEST_FAIL_META=1 makes every metadata growth fail, to check that a
    // failed growth rolls a cutover back and refuses the batch instead of letting kernels read past the metadata.
    if (const char * f = getenv("GGML_KV_TIER_TEST_FAIL_META"); f && atoi(f) != 0) {
        return false;
    }
    ggml_cuda_set_device(b->device);
    CUDA_CHECK(cudaDeviceSynchronize());
    for (auto & e : b->tensors) {
        const uint32_t need = std::min(need_records, e->records);
        if (need <= e->meta_cap) {
            continue;
        }
        const uint32_t cap = ggml_kv_tier_meta_grow_cap(e->meta_cap, need, e->records);
        char * nb = nullptr;
        if (cudaMalloc(&nb, ggml_kv_tier_meta_buf_bytes(spec.heads_local, spec.meta_head_bytes, cap)) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        const size_t old_bytes = kv_tier_meta_rec_bytes(spec, e->meta_cap);
        const size_t new_bytes = kv_tier_meta_rec_bytes(spec, cap);
        if (e->meta_rec != nullptr && old_bytes > 0) {
            CUDA_CHECK(cudaMemcpy(nb, e->meta_rec, old_bytes, cudaMemcpyDeviceToDevice));
        }
        CUDA_CHECK(cudaMemset(nb + old_bytes, 0, new_bytes - old_bytes));
        if (e->meta_rec != nullptr) {
            CUDA_CHECK(cudaFree(e->meta_rec));
        }
        e->meta_rec = nb;
        e->meta_cap = cap;
        e->map.base.meta = nb;
        if (e->device_map != nullptr) {
            CUDA_CHECK(cudaMemcpy(e->device_map, &e->map, sizeof(e->map), cudaMemcpyHostToDevice));
        }
    }
    return true;
}

static size_t kv_tier_meta_layout(kv_tier_tensor * e, uint32_t slots, uint32_t stage_units,
        const ggml_kv_tier_spec & spec, char * base) {
    size_t off = 0;
    auto take = [&](size_t bytes) -> char * {
        char * p = (base && bytes > 0) ? (base + off) : nullptr;
        off += align_up(bytes, 256);
        return p;
    };
    const size_t total_units = e->total_units;
    char * meta       = e->meta_rec; // separate, grown with the record high-water (kv_tier_meta_reserve)
    char * table      = take(total_units * sizeof(int32_t));
    char * tags       = take(size_t(slots) * sizeof(int32_t));
    char * stamp      = take(size_t(slots) * sizeof(uint32_t));
    char * ref        = take(size_t(slots) * sizeof(int32_t));
    char * imp16      = take(size_t(slots) * sizeof(uint32_t));
    const size_t pool_cap = (spec.unit_cells == GGML_QSA_PAGE_CELLS) ? (total_units + 1024u) : 0u;
    char * unit_imp   = take(total_units * sizeof(uint16_t));
    char * log_imp    = take(std::max(total_units, pool_cap) * sizeof(uint16_t));
    char * pool_cell  = take(pool_cap * sizeof(int32_t));
    char * pool_mask  = take(pool_cap * sizeof(uint32_t));
    char * pool_cnt   = take(pool_cap > 0 ? sizeof(uint32_t) : 0u);
    char * seen_unit  = take(total_units * sizeof(uint32_t));
    char * evac_valid = take(size_t(e->records) * sizeof(uint32_t));
    char * evac_dirty = take(size_t(e->records) * sizeof(uint32_t));
    char * evac_scr   = take(size_t(e->records) * sizeof(uint32_t));
    char * rec_gen    = take(size_t(e->records) * sizeof(uint32_t));
    char * miss_page  = take(size_t(slots) * sizeof(int32_t));
    char * miss_slot  = take(size_t(slots) * sizeof(int32_t));
    char * ctl        = take(KV_TIER_CTL_WORDS * sizeof(uint32_t));
    char * stage_page = take(size_t(stage_units) * sizeof(int32_t));
    char * stage_ctl  = take(stage_units > 0 ? KV_TIER_STAGE_CTL_WORDS * sizeof(uint32_t) : 0);
    char * snap_gen   = take(stage_units > 0 ? size_t(stage_units) * sizeof(uint32_t) : 0);
    char * stage_hit  = take(stage_units > 0 ? size_t(stage_units) * sizeof(uint32_t) : 0);
    char * pf_slot_ep = take(size_t(slots) * sizeof(uint32_t));
    char * ovf_epoch  = take(total_units * sizeof(uint32_t));
    char * pf_stats   = take(size_t(KV_TIER_PF_STAT_WORDS) * sizeof(uint64_t));
    const size_t j3_desc0_cap  = size_t(GGML_SJKVARN_DESC_N_ENTRIES) + size_t(e->records);
    const size_t j3_units0_cap = total_units;
    char * j3_desc0   = take(j3_desc0_cap * sizeof(int32_t));
    char * j3_units0  = take(j3_units0_cap * sizeof(float));
    char * dmap       = take(sizeof(ggml_cuda_tiered_map));

    if (base) {
        auto & tm = e->map;
        auto & m  = tm.base;
        m = {};
        m.host        = e->host_dev;
        m.card        = e->vmm_ptr; // head of layer's VMM reservation: pointer stays fixed across Stage 2 -> 3!
        m.meta        = meta;
        m.table       = reinterpret_cast<int32_t *>(table);
        m.tags        = reinterpret_cast<int32_t *>(tags);
        m.stamp       = reinterpret_cast<uint32_t *>(stamp);
        m.ref         = reinterpret_cast<int32_t *>(ref);
        m.miss_page   = reinterpret_cast<int32_t *>(miss_page);
        m.miss_slot   = reinterpret_cast<int32_t *>(miss_slot);
        m.ctl         = reinterpret_cast<uint32_t *>(ctl);
        m.slots       = slots;
        m.records     = e->records;
        m.group       = spec.record_cells;
        m.heads       = spec.heads_local;
        m.stride      = spec.record_stride;
        m.cells       = spec.unit_cells;
        m.stage_page  = stage_units > 0 ? reinterpret_cast<int32_t *>(stage_page) : nullptr;
        m.stage_ctl   = stage_units > 0 ? reinterpret_cast<uint32_t *>(stage_ctl) : nullptr;
        m.stage_n     = stage_units;

        tm.unit_head_bytes  = uint32_t(spec.unit_head_bytes);
        tm.meta_head_bytes  = uint32_t(spec.meta_head_bytes);
        tm.imp16            = reinterpret_cast<uint32_t *>(imp16);
        tm.unit_imp         = reinterpret_cast<uint16_t *>(unit_imp);
        tm.seen_unit        = reinterpret_cast<uint32_t *>(seen_unit);
        tm.evac_valid       = reinterpret_cast<uint32_t *>(evac_valid);
        tm.evac_dirty       = reinterpret_cast<uint32_t *>(evac_dirty);
        tm.rec_gen          = reinterpret_cast<uint32_t *>(rec_gen);
        tm.ahead_snap_gen   = stage_units > 0 ? reinterpret_cast<uint32_t *>(snap_gen) : nullptr;
        tm.stage_hit        = stage_units > 0 ? reinterpret_cast<uint32_t *>(stage_hit) : nullptr;
        tm.ahead_mirror_dev  = nullptr;
        tm.ahead_applied_dev = nullptr;
        tm.ahead_ctl_dev     = nullptr;
        tm.pf_slot_epoch     = reinterpret_cast<uint32_t *>(pf_slot_ep);
        tm.overflow_epoch    = reinterpret_cast<uint32_t *>(ovf_epoch);
        tm.pf_stats          = reinterpret_cast<uint64_t *>(pf_stats);
        tm.pf_stats_host     = nullptr;
        e->logical_unit_imp       = reinterpret_cast<uint16_t *>(log_imp);
        e->logical_pool_cell      = pool_cap > 0 ? reinterpret_cast<int32_t *>(pool_cell) : nullptr;
        e->logical_pool_mask      = pool_cap > 0 ? reinterpret_cast<uint32_t *>(pool_mask) : nullptr;
        e->logical_pool_count     = pool_cap > 0 ? reinterpret_cast<uint32_t *>(pool_cnt) : nullptr;
        e->logical_pool_cap       = uint32_t(pool_cap);
        e->logical_scores_pool_mode = false;
        e->evac_rec_scratch       = reinterpret_cast<uint32_t *>(evac_scr);
        e->device_map             = reinterpret_cast<ggml_cuda_tiered_map *>(dmap);
        // Pre-carve src 0 look-ahead scratch directly inside meta_pool so pointers stay stable
        // across graph captures (0 per-request cudaMallocs, 0 LSA J3 scratch generation re-captures!).
        e->j3_desc[0]        = reinterpret_cast<int32_t *>(j3_desc0);
        e->j3_desc_cap[0]    = j3_desc0_cap;
        e->j3_desc_owned[0]  = false;
        e->j3_units[0]       = reinterpret_cast<float *>(j3_units0);
        e->j3_units_cap[0]   = j3_units0_cap;
        e->j3_units_owned[0] = false;
    }
    return off;
}

// Carve one layer's probation ring from `base`, laid out as ggml_kv_tier_probation_layer_bytes sizes it.
static ggml_kv_tier_probation kv_tier_probation_layout(char * base, uint32_t n, size_t total_units, size_t strip_bytes) {
    size_t off = 0;
    auto take = [&](size_t bytes) {
        char * p = base + off;
        off += align_up(bytes, size_t(GGML_KV_TIER_PROBATION_ALIGN));
        return p;
    };
    const size_t words = size_t(n) * sizeof(uint32_t);
    ggml_kv_tier_probation pb;
    pb.data    = take(size_t(n) * strip_bytes);
    pb.map     = reinterpret_cast<int32_t *>(take(total_units * sizeof(int32_t)));
    pb.tag     = reinterpret_cast<int32_t *>(take(words));
    pb.gen     = reinterpret_cast<uint32_t *>(take(words));
    pb.stamp   = reinterpret_cast<uint32_t *>(take(words));
    pb.src     = reinterpret_cast<int32_t *>(take(words));
    pb.ev_unit = reinterpret_cast<int32_t *>(take(words));
    pb.ev_slot = reinterpret_cast<int32_t *>(take(words));
    pb.hand    = reinterpret_cast<uint32_t *>(take(sizeof(uint32_t)));
    pb.n       = n;
    GGML_ASSERT(off == ggml_kv_tier_probation_layer_bytes(n, total_units, strip_bytes));
    return pb;
}

// The rings are optional: without the VRAM for them above the hard reserve the tier runs without probation.
static void kv_tier_probation_alloc(kv_tier_buffer * b, uint32_t n) {
    if (n == 0) {
        return;
    }
    if (kv_tier_strips_mode() != 0) {
        // kv_tier_want_serve assigns slots outside a resolve and saves nothing to the rings, so an entry could name a slot never written
        GGML_LOG_WARN("[KV-TIER] no probation slots with GGML_CUDA_AMP_SJ_TIER\n");
        return;
    }
    const size_t strip_bytes = size_t(b->type->spec.heads_local) * b->type->spec.unit_head_bytes;
    size_t total = 0;
    for (const auto & e : b->tensors) {
        total += ggml_kv_tier_probation_layer_bytes(n, e->total_units, strip_bytes);
    }
    if (!kv_tier_check_hard_reserve_for_growth(b, total)) {
        return;
    }
    if (cudaMalloc(&b->prob_buf, total) != cudaSuccess) {
        (void) cudaGetLastError();
        b->prob_buf = nullptr;
        return;
    }
    CUDA_CHECK(cudaMemset(b->prob_buf, 0, total));
    b->prob_buf_bytes = total;
    b->prob_units     = n;
}

// One summary per Stage 2/3 lifetime, read back while the metadata pool is still allocated.
static void kv_tier_log_transfer_summary(kv_tier_buffer * b) {
    if (b->stage == GGML_KV_TIER_STAGE1_FULL_VRAM || b->meta_pool == nullptr) {
        return; // also a cutover that rolled back before its counters were initialized
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    const ggml_kv_tier_spec & spec = b->type->spec;
    const size_t unit_bytes = size_t(spec.heads_local) * spec.unit_head_bytes;
    size_t   kv_bytes = 0, hot_bytes = 0;
    uint64_t assigned = 0, miss_resolves = 0, resolves = 0, staged = 0, overflow = 0;
    int64_t  bypass_calls = 0, cold_recs = 0;
    for (const auto & e : b->tensors) {
        const auto & m = e->map.base;
        kv_bytes     += e->nbytes;
        hot_bytes    += size_t(m.slots) * unit_bytes;
        resolves     += e->assign_launched;
        bypass_calls += e->bypass_calls;
        cold_recs    += e->bypass_cold_recs;
        uint32_t ctl[KV_TIER_CTL_WORDS] = {};
        uint32_t stage_ctl[KV_TIER_STAGE_CTL_WORDS] = {};
        uint64_t pf_stats[KV_TIER_PF_STAT_WORDS] = {};
        if ((m.ctl != nullptr && cudaMemcpy(ctl, m.ctl, sizeof(ctl), cudaMemcpyDeviceToHost) != cudaSuccess) ||
                (m.stage_ctl != nullptr && m.stage_n > 0 &&
                 cudaMemcpy(stage_ctl, m.stage_ctl, sizeof(stage_ctl), cudaMemcpyDeviceToHost) != cudaSuccess) ||
                (e->map.pf_stats != nullptr &&
                 cudaMemcpy(pf_stats, e->map.pf_stats, sizeof(pf_stats), cudaMemcpyDeviceToHost) != cudaSuccess)) {
            (void) cudaGetLastError();
            return;
        }
        auto u64 = [](const uint32_t * w) { return uint64_t(w[0]) | (uint64_t(w[1]) << 32); };
        assigned      += u64(ctl + 8);
        miss_resolves += u64(ctl + 12);
        staged        += u64(stage_ctl + 2);
        overflow      += pf_stats[8];
    }
    const uint64_t h2d = b->h2d_dma_bytes.load(std::memory_order_relaxed);
    const uint64_t d2h = b->d2h_dma_bytes.load(std::memory_order_relaxed);
    if (h2d == 0 && d2h == 0 && resolves == 0 && bypass_calls == 0) {
        return;
    }
    auto mib = [](uint64_t bytes) { return double(bytes) / (1024.0 * 1024.0); };
    GGML_LOG_WARN("[KV-TIER] H2D transfer summary (dev=%d, layers=%zu, %u-cell units): KV %.1f MiB, hot VRAM %.1f MiB, staging %.1f MiB | "
            "DMA H2D %.1f MiB, D2H %.1f MiB | resolves %llu (%llu with misses): assigned %llu units (%.1f MiB), staged %llu (%.1f MiB), "
            "ahead by kernel %llu (%.1f MiB), stage_overflow %llu (%.1f MiB read in place)\n",
            b->device, b->tensors.size(), spec.unit_cells, mib(kv_bytes), mib(hot_bytes), mib(b->stage_buf_bytes), mib(h2d), mib(d2h),
            (unsigned long long) resolves, (unsigned long long) miss_resolves,
            (unsigned long long) assigned, mib(assigned * unit_bytes),
            (unsigned long long) staged, mib(staged * unit_bytes),
            (unsigned long long) b->ahead_repacked_units, mib(b->ahead_repacked_units * unit_bytes),
            (unsigned long long) overflow, mib(overflow * unit_bytes));
    if (bypass_calls > 0) {
        GGML_LOG_WARN("[KV-TIER] H2D transfer summary (dev=%d): prefill bypass (> 8 rows, no CLOCK) %lld layer calls, "
                "~%.1f MiB cold body read from the host master (estimate, one pass per call)\n",
                b->device, (long long) bypass_calls, mib(uint64_t(std::max<int64_t>(0, cold_recs)) * spec.record_stride));
    }
}

static void kv_tier_free_stage23_resources(kv_tier_buffer * b, bool preserve_head_pages = false, bool keep_host = false) {
    ggml_cuda_set_device(b->device);
    kv_tier_log_transfer_summary(b);
    b->h2d_dma_bytes.store(0, std::memory_order_relaxed);
    b->d2h_dma_bytes.store(0, std::memory_order_relaxed);
    b->ahead_repacked_units = 0;
    if (b->copy_stream != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(b->copy_stream));
        CUDA_CHECK(cudaStreamDestroy(b->copy_stream));
        b->copy_stream = nullptr;
    }
    if (b->stage_stream != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(b->stage_stream));
        CUDA_CHECK(cudaStreamDestroy(b->stage_stream));
        b->stage_stream = nullptr;
    }
    if (b->pf_stream != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(b->pf_stream));
        CUDA_CHECK(cudaStreamDestroy(b->pf_stream));
        b->pf_stream = nullptr;
    }
    if (b->prep_ready_ev != nullptr) {
        CUDA_CHECK(cudaEventDestroy(b->prep_ready_ev));
        b->prep_ready_ev = nullptr;
    }
    if (b->stage_done_ev != nullptr) {
        CUDA_CHECK(cudaEventDestroy(b->stage_done_ev));
        b->stage_done_ev = nullptr;
    }
    if (b->pf_fork_ev != nullptr) {
        CUDA_CHECK(cudaEventDestroy(b->pf_fork_ev));
        b->pf_fork_ev = nullptr;
    }
    {
        std::lock_guard<std::mutex> slock(b->stage_mtx);
        b->stage_pending   = false;
        b->stage_owner_ctx = nullptr;
        b->ahead_layer     = -1;
        b->ahead_owner_ctx = nullptr;
    }
    {
        std::lock_guard<std::mutex> plock(b->pf_mtx);
        b->pf_ever_issued = false;
    }
    if (b->pf_stats_host != nullptr) {
        uint64_t tot_calls = 0, tot_assigned = 0, tot_hits = 0, tot_own = 0;
        uint64_t tot_hot_a = 0, tot_hot_pcie = 0, tot_st_pcie = 0, tot_prom_hits = 0, tot_overflow = 0;
        uint64_t tot_prob_hits = 0, tot_prob_prom = 0, tot_prob_ins = 0, tot_prob_evict = 0;
        uint64_t tot_pf_prob = 0, tot_ahead = 0, tot_xl_issued = 0, tot_xl_hits = 0, tot_xl_waste = 0;
        for (size_t li = 0; li < b->tensors.size(); ++li) {
            const uint64_t * p = b->pf_stats_host + li * size_t(KV_TIER_PF_STAT_WORDS);
            tot_calls     += p[0];
            tot_assigned  += p[1];
            tot_hits      += p[2];
            tot_own       += p[3];
            tot_hot_a     += p[4];
            tot_hot_pcie  += p[5];
            tot_st_pcie   += p[6];
            tot_prom_hits += p[7];
            tot_overflow  += p[8];
            tot_prob_hits  += p[9];
            tot_prob_prom  += p[10];
            tot_prob_ins   += p[11];
            tot_prob_evict += p[12];
            tot_pf_prob    += p[13];
            tot_xl_issued  += p[14];
            tot_xl_hits    += p[15];
            tot_xl_waste   += p[16];
            tot_ahead      += p[17];
        }
        if (tot_calls > 0 || tot_own > 0) {
            GGML_LOG_WARN("[KV-TIER] LSA prefetch summary (dev=%d, layers=%zu, stage_n=%u): calls=%llu assigned=%llu hits=%llu own_resolves=%llu own_hot_assigns=%llu own_hot_pcie=%llu own_staged_pcie=%llu pf_promote_hits=%llu\n",
                    b->device, b->tensors.size(), b->stage_units,
                    (unsigned long long) tot_calls, (unsigned long long) tot_assigned,
                    (unsigned long long) tot_hits, (unsigned long long) tot_own,
                    (unsigned long long) tot_hot_a, (unsigned long long) tot_hot_pcie,
                    (unsigned long long) tot_st_pcie, (unsigned long long) tot_prom_hits);
            const ggml_kv_tier_spec & spec = b->type->spec;
            const uint32_t protect   = b->tensors.empty() ? 1u : b->tensors[0]->map.base.protect;
            const uint32_t admit_win = b->tensors.empty() ? 0u : b->tensors[0]->map.admit_win;
            GGML_LOG_WARN("[KV-TIER] demand summary (dev=%d): unit=%u cells heads=%u strip_bytes=%zu stage_n=%u protect=%u admit_win=%u demand_misses=%llu promoted_hits=%llu stage_overflow=%llu\n",
                    b->device, spec.unit_cells, spec.heads_local, size_t(spec.heads_local) * spec.unit_head_bytes, b->stage_units,
                    protect, ggml_kv_tier_admit_window(protect, admit_win),
                    (unsigned long long) ggml_kv_tier_demand_misses(tot_hot_pcie, tot_st_pcie, tot_overflow),
                    (unsigned long long) tot_prom_hits, (unsigned long long) tot_overflow);
            if (b->prob_units > 0) {
                GGML_LOG_WARN("[KV-TIER] probation summary (dev=%d): probation_slots=%u probation_mib=%.1f hot_slots=%u probation_hits=%llu probation_promotions=%llu probation_inserts=%llu probation_evictions=%llu\n",
                        b->device, b->prob_units, double(b->prob_buf_bytes) / (1024.0 * 1024.0), b->target_hot_units,
                        (unsigned long long) tot_prob_hits, (unsigned long long) tot_prob_prom,
                        (unsigned long long) tot_prob_ins, (unsigned long long) tot_prob_evict);
            }
            const uint64_t strip_bytes = uint64_t(spec.heads_local) * spec.unit_head_bytes;
            const uint64_t demand      = ggml_kv_tier_demand_misses(tot_hot_pcie, tot_st_pcie, tot_overflow);
            const uint64_t net_pcie    = ggml_kv_tier_net_pcie_bytes(demand, tot_assigned + tot_ahead, tot_pf_prob, strip_bytes);
            GGML_LOG_WARN("[KV-TIER] traffic summary (dev=%d): xlayer_pf_issued=%llu xlayer_pf_hits=%llu xlayer_pf_waste=%llu cold_precision=%.3f probation_hits=%llu probation_promotions=%llu stage_overflow=%llu demand_misses=%llu net_pcie_bytes=%llu delta_vs_no_prefetch_no_probation=%lld\n",
                    b->device, (unsigned long long) tot_xl_issued, (unsigned long long) tot_xl_hits, (unsigned long long) tot_xl_waste,
                    ggml_kv_tier_pf_precision(tot_xl_hits, tot_xl_waste), (unsigned long long) tot_prob_hits, (unsigned long long) tot_prob_prom,
                    (unsigned long long) tot_overflow, (unsigned long long) demand, (unsigned long long) net_pcie,
                    (long long) ggml_kv_tier_pcie_delta_bytes(net_pcie, demand, tot_prob_hits, tot_hits, strip_bytes));
            for (size_t li = 0; li < b->tensors.size(); ++li) {
                const uint64_t * p = b->pf_stats_host + li * size_t(KV_TIER_PF_STAT_WORDS);
                const uint64_t   d = ggml_kv_tier_demand_misses(p[5], p[6], p[8]);
                if (d + p[1] + p[9] + p[17] == 0) {
                    continue;
                }
                const uint64_t net = ggml_kv_tier_net_pcie_bytes(d, p[1] + p[17], p[13], strip_bytes);
                GGML_LOG_INFO("[KV-TIER]   body %zu: xl_issued=%llu xl_hits=%llu xl_waste=%llu prob_hits=%llu prob_prom=%llu overflow=%llu demand=%llu net_pcie_bytes=%llu delta=%lld\n",
                        li, (unsigned long long) p[14], (unsigned long long) p[15], (unsigned long long) p[16],
                        (unsigned long long) p[9], (unsigned long long) p[10], (unsigned long long) p[8], (unsigned long long) d,
                        (unsigned long long) net, (long long) ggml_kv_tier_pcie_delta_bytes(net, d, p[9], p[2], strip_bytes));
            }
        }
        CUDA_CHECK(cudaFreeHost(b->pf_stats_host));
        b->pf_stats_host       = nullptr;
        b->pf_stats_dev        = nullptr;
        b->pf_stats_host_bytes = 0;
    }
    if (b->ahead_host_buf != nullptr) {
        CUDA_CHECK(cudaFreeHost(b->ahead_host_buf));
        b->ahead_host_buf   = nullptr;
        b->ahead_host_dev   = nullptr;
        b->ahead_host_bytes = 0;
    }
    if (b->stage_buf != nullptr) {
        CUDA_CHECK(cudaFree(b->stage_buf));
        b->stage_buf = nullptr;
    }
    if (b->stage_buf2 != nullptr) {
        CUDA_CHECK(cudaFree(b->stage_buf2));
        b->stage_buf2 = nullptr;
    }
    b->stage_buf_bytes = 0;
    if (b->prob_buf != nullptr) {
        CUDA_CHECK(cudaFree(b->prob_buf));
        b->prob_buf = nullptr;
    }
    b->prob_buf_bytes = 0;
    b->prob_units     = 0;
    if (b->meta_pool != nullptr) {
        CUDA_CHECK(cudaFree(b->meta_pool));
        b->meta_pool = nullptr;
    }
    b->meta_pool_bytes = 0;
    if (b->want_buf != nullptr) {
        CUDA_CHECK(cudaFree(b->want_buf));
        b->want_buf = nullptr;
    }
    if (b->want_flags != nullptr) {
        CUDA_CHECK(cudaFreeHost(b->want_flags));
        b->want_flags = nullptr;
    }
    b->want_ctx = nullptr;
    if (!keep_host) {
        kv_tier_free_host_master(b);
        b->parked = false;
    }
    for (auto & e : b->tensors) {
        if (e->meta_rec != nullptr) {
            CUDA_CHECK(cudaFree(e->meta_rec));
            e->meta_rec = nullptr;
        }
        e->meta_cap = 0;
        e->map              = {};
        e->device_map       = nullptr;
        e->evac_rec_scratch = nullptr;
        e->host_cpu         = nullptr;
        e->host_dev         = nullptr;
        e->use_device_map   = false;
        e->host_valid.clear();
        e->vmm_table_live.clear();
        e->in_evac_queue.clear();
        e->evac_order.clear();
        e->evac_cursor        = 0;
        e->evac_target        = 0;
        e->logical_unit_imp         = nullptr;
        e->logical_pool_cell        = nullptr;
        e->logical_pool_mask        = nullptr;
        e->logical_pool_count       = nullptr;
        e->logical_pool_cap         = 0;
        e->has_logical_scores       = false;
        e->logical_scores_pool_mode = false;
        e->ahead_mirror_host        = nullptr;
        e->ahead_applied_host       = nullptr;
        e->ahead_ctl_host           = nullptr;
        e->reset_launched           = 0;
        e->assign_launched          = 0;
        e->mirror_valid             = false;
        e->live_records             = 0;
        e->bypass_calls             = 0;
        e->bypass_cold_recs         = 0;
        e->strip_bypass_open        = false;
        for (int s = 0; s < GGML_LSA_PREFETCH_SOURCES; ++s) {
            if (e->j3_desc[s] != nullptr && e->j3_desc_owned[s]) {
                CUDA_CHECK(cudaFree(e->j3_desc[s]));
            }
            e->j3_desc[s]       = nullptr;
            e->j3_desc_cap[s]   = 0;
            e->j3_desc_owned[s] = false;
            if (e->j3_units[s] != nullptr && e->j3_units_owned[s]) {
                CUDA_CHECK(cudaFree(e->j3_units[s]));
            }
            e->j3_units[s]       = nullptr;
            e->j3_units_cap[s]   = 0;
            e->j3_units_owned[s] = false;
            e->j3_issued[s]      = false;
        }
        if (e->pf_done_ev != nullptr) {
            CUDA_CHECK(cudaEventDestroy(e->pf_done_ev));
            e->pf_done_ev = nullptr;
        }
        e->pf_pending   = false;
        e->pf_owner_ctx = nullptr;
        e->want                     = nullptr;
        e->want_flag                = nullptr;
        e->want_flag_dev            = nullptr;
        if (!preserve_head_pages) {
            e->head_pages = 0;
        }
    }
    // R6-B1: Purge any captured/pending graph accounting & replay entries referencing this buffer's tensors!
    {
        auto belongs_to_b = [&](const kv_tier_tensor * ptr) {
            for (const auto & t : b->tensors) {
                if (t.get() == ptr) {
                    return true;
                }
            }
            return false;
        };
        std::lock_guard<std::mutex> clock(g_kv_tier_cap_mutex);
        for (auto it = g_kv_tier_capturing.begin(); it != g_kv_tier_capturing.end(); ) {
            auto & v = it->second;
            v.erase(std::remove_if(v.begin(), v.end(), [&](const kv_tier_cap_entry & ce) {
                return belongs_to_b(ce.e);
            }), v.end());
            if (v.empty()) { it = g_kv_tier_capturing.erase(it); } else { ++it; }
        }
        for (auto it = g_kv_tier_exec_counts.begin(); it != g_kv_tier_exec_counts.end(); ) {
            auto & v = it->second.entries;
            v.erase(std::remove_if(v.begin(), v.end(), [&](const kv_tier_cap_entry & ce) {
                return belongs_to_b(ce.e);
            }), v.end());
            if (v.empty()) { it = g_kv_tier_exec_counts.erase(it); } else { ++it; }
        }
    }
    {
        std::lock_guard<std::mutex> rlock(g_kv_tier_replay_mutex);
        for (auto & kv : g_kv_tier_replay_map) {
            auto & ns = kv.second.nodes;
            const size_t before = ns.size();
            ns.erase(std::remove_if(ns.begin(), ns.end(), [&](const kv_tier_replay_node & rn) {
                return rn.buf == b;
            }), ns.end());
            if (ns.size() != before) {
                kv.second.ok = false;
            }
        }
    }
    if (b->repacked_s2_counted) {
        b->repacked_s2_counted = false;
        if (b->device >= 0 && b->device < GGML_CUDA_MAX_DEVICES) {
            g_kv_tier_repacked_s2_dev[b->device].fetch_sub(1u, std::memory_order_acq_rel);
        }
    }
    const bool had_active_device_map = b->use_device_map;
    if (b->use_device_map) {
        b->use_device_map = false;
        if (b->type) {
            b->type->active_tiered_buffers.fetch_sub(1u, std::memory_order_acq_rel);
        }
        g_kv_tier_active_buffers.fetch_sub(1u, std::memory_order_acq_rel);
    }
    // R4-M7: Repacked Stage 2 bypasses CUDA graphs (never captures device_map/evac_dirty into a graph),
    // so only buffers that actually published use_device_map need a graph-generation bump when freeing!
    if (had_active_device_map) {
        g_kv_tier_gen.fetch_add(1ULL, std::memory_order_acq_rel);
    }
    b->stage_units      = 0;
    b->target_hot_units = 0;
    b->evac_done_bytes  = 0;
    b->evac_total_bytes = 0;
}

// Recompute minimal VMM page ranges needed across all layers in Stage 2/3 and unmap freed tail pages.
static bool kv_tier_update_vmm_ranges(kv_tier_buffer * b, ggml_backend_t owning_be) {
    if (!b->vmm) {
        return false;
    }
    std::vector<size_t> off, len;
    off.reserve(b->tensors.size() * 2);
    len.reserve(b->tensors.size() * 2);

    for (const auto & e : b->tensors) {
        if (e->nbytes == 0) {
            continue;
        }
        const size_t head_bytes = size_t(e->head_pages) * b->vmm_page;
        if (head_bytes > 0) {
            off.push_back(e->vmm_off);
            len.push_back(std::min(head_bytes, align_up(e->nbytes, b->vmm_page)));
        }
        if (b->stage == GGML_KV_TIER_STAGE2_CUTOVER) {
            const size_t total_pages = align_up(e->nbytes, b->vmm_page) / b->vmm_page;
            const size_t stride      = b->type->spec.record_stride;
            for (size_t p = e->head_pages; p < total_pages; ++p) {
                const size_t p_lo = p * b->vmm_page;
                const size_t p_hi = std::min(e->nbytes, (p + 1) * b->vmm_page);
                if (p_lo >= p_hi) {
                    continue;
                }
                const uint32_t r0 = uint32_t(p_lo / stride);
                // In-place Stage 2 (seals already go to host_dev): keep tail pages while ANY overlapping
                // record either has host_valid==0 OR still has a live device table entry (vmm_table_live!=0) (B5).
                // Repacked Stage 2 (seals still write vmm_ptr until Stage 3): preserve mapped Stage 1 window
                // [0, mapped_cap) without ever mapping untouched unsealed tail pages >= mapped_cap!
                const uint32_t mapped_cap = b->in_place_codec
                        ? e->evac_target
                        : std::min(e->records, std::max(e->evac_target, b->stage1_mapped_groups));
                const uint32_t r1 = std::min<uint32_t>(mapped_cap, uint32_t((p_hi + stride - 1) / stride));
                bool need_page = false;
                for (uint32_t r = r0; r < r1; ++r) {
                    if (!b->in_place_codec ||
                        (r < e->host_valid.size() && e->host_valid[r] == 0) ||
                        (r < e->vmm_table_live.size() && e->vmm_table_live[r] != 0)) {
                        need_page = true;
                        break;
                    }
                }
                if (need_page) {
                    off.push_back(e->vmm_off + p_lo);
                    len.push_back(b->vmm_page);
                }
            }
        }
    }

    if (owning_be != nullptr) {
        return ggml_cuda_elastic_set_ranges(b->vmm, off.data(), len.data(), int(off.size()),
                kv_tier_sync_backend_cb, owning_be);
    }
    return ggml_cuda_elastic_set_ranges(b->vmm, off.data(), len.data(), int(off.size()));
}

static void kv_tier_clear_tail_table_records(kv_tier_buffer * b, kv_tier_tensor * e, const std::vector<uint32_t> & recs) {
    if (!b->in_place_codec || recs.empty() || !e->device_map || !e->evac_rec_scratch) {
        return;
    }
    ggml_cuda_set_device(b->device);
    cudaStream_t strm = b->copy_stream ? b->copy_stream : cudaStreamPerThread;
    const size_t n = std::min<size_t>(recs.size(), e->records);
    CUDA_CHECK(cudaMemcpyAsync(e->evac_rec_scratch, recs.data(), n * sizeof(uint32_t),
            cudaMemcpyHostToDevice, strm));
    const uint32_t nblk = uint32_t((n + 255u) / 256u);
    kv_tier_mark_evac_records_kernel<<<nblk, 256, 0, strm>>>(
            e->device_map, e->evac_rec_scratch, uint32_t(n), 1);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(strm));
    for (size_t i = 0; i < n; ++i) {
        const uint32_t r = recs[i];
        if (r < e->vmm_table_live.size()) {
            e->vmm_table_live[r] = 0;
        }
    }
}

static void kv_tier_refresh_written_range(kv_tier_buffer * b, kv_tier_tensor * e, size_t offset, size_t size) {
    if (!size || !e->use_device_map || !e->device_map) {
        return;
    }
    const size_t stride = b->type->spec.record_stride;
    const size_t first  = offset / stride;
    const size_t end    = std::min<size_t>(e->records, (offset + size - 1) / stride + 1);
    if (first >= end) {
        return;
    }
    ggml_cuda_set_device(b->device);
    cudaStream_t strm = b->copy_stream ? b->copy_stream : cudaStreamPerThread;
    kv_tier_refresh_kernel<<<dim3(uint32_t(end - first), e->map.base.heads), 128, 0, strm>>>(
            e->device_map, nullptr, int(first), int(end));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(strm));
}

// ============================================================================
// ggml_backend_buffer_i Callbacks
// ============================================================================

static void kv_tier_buf_free(ggml_backend_buffer_t buffer) {
    ggml_cuda_sj_kvarn_seal_keep_on_buffer_free(buffer);
    auto * b = static_cast<kv_tier_buffer *>(buffer->context);
    {
        std::lock_guard<std::mutex> lock(g_kv_tier_buffers_mutex);
        g_kv_tier_buffers.erase(std::remove(g_kv_tier_buffers.begin(), g_kv_tier_buffers.end(), b),
                g_kv_tier_buffers.end());
    }
    kv_tier_free_stage23_resources(b);
    {
        std::lock_guard<std::mutex> lock(g_kv_tier_score_mutex);
        for (auto it = g_kv_tier_score_map.begin(); it != g_kv_tier_score_map.end(); ) {
            const ggml_tensor * root = it->second.body;
            while (root && root->view_src) root = root->view_src;
            if (root && root->buffer == buffer) {
                it = g_kv_tier_score_map.erase(it);
            } else {
                ++it;
            }
        }
        g_kv_tier_score_sink_count.store((uint32_t) g_kv_tier_score_map.size(), std::memory_order_release);
    }
    if (b->vmm != nullptr) {
        ggml_cuda_elastic_destroy(b->vmm);
        b->vmm = nullptr;
    }
    delete b;
}

static void * kv_tier_buf_base(ggml_backend_buffer_t buffer) {
    return static_cast<kv_tier_buffer *>(buffer->context)->vmm_base;
}

static ggml_status kv_tier_buf_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    if (tensor->view_src != nullptr) {
        return GGML_STATUS_SUCCESS;
    }
    auto * b = static_cast<kv_tier_buffer *>(buffer->context);
    const auto & spec = b->type->spec;
    const size_t nbytes = ggml_nbytes(tensor);
    if (tensor->type != GGML_TYPE_I8 || spec.record_stride == 0 || (nbytes % spec.record_stride) != 0) {
        return GGML_STATUS_FAILED;
    }
    const uintptr_t vmm_base_u = reinterpret_cast<uintptr_t>(b->vmm_base);
    const uintptr_t data_u     = reinterpret_cast<uintptr_t>(tensor->data);
    if (data_u < vmm_base_u) {
        return GGML_STATUS_FAILED;
    }
    auto e = std::make_unique<kv_tier_tensor>();
    e->device         = b->device;
    e->vmm_off        = size_t(data_u - vmm_base_u);
    e->nbytes         = nbytes;
    e->vmm_ptr        = static_cast<char *>(tensor->data);
    e->records        = uint32_t(nbytes / spec.record_stride);
    e->units_per_rec  = spec.record_cells / spec.unit_cells;
    e->total_units    = e->records * e->units_per_rec;
    // Query actual physically mapped boot prefix from VMM (B1: supports partial first_ranges at boot!).
    const size_t mapped_prefix = b->vmm
            ? ggml_cuda_elastic_mapped_prefix(b->vmm, e->vmm_off, nbytes)
            : (align_up(nbytes, b->vmm_page) / b->vmm_page);
    e->head_pages     = uint32_t(mapped_prefix);
    e->use_device_map = false;
    const uint32_t mapped_recs = uint32_t(std::min<size_t>(e->records,
            (size_t(e->head_pages) * b->vmm_page) / spec.record_stride));
    if (b->tensors.empty()) {
        b->stage1_mapped_groups = mapped_recs;
    } else {
        b->stage1_mapped_groups = std::min(b->stage1_mapped_groups, mapped_recs);
    }
    tensor->extra = e.get();
    b->tensors.push_back(std::move(e));
    return GGML_STATUS_SUCCESS;
}

// Materialize full existing record bytes from VMM into host_cpu before a partial Stage 2 set/memset (H2).
static void kv_tier_materialize_partial_records(
        kv_tier_buffer * b, kv_tier_tensor * e, size_t abs_off, size_t size,
        const std::vector<uint32_t> & dev_dirty) {
    if (b->stage != GGML_KV_TIER_STAGE2_CUTOVER || !e->host_cpu) {
        return;
    }
    const size_t stride = b->type->spec.record_stride;
    const size_t r0 = abs_off / stride;
    const size_t r1 = std::min<size_t>(e->records, (abs_off + size - 1) / stride + 1);
    const uint32_t vmm_mapped_rec_cap = e->use_device_map
            ? e->evac_target
            : std::min(e->records, std::max(e->evac_target, b->stage1_mapped_groups));
    for (size_t r = r0; r < r1; ++r) {
        const size_t rec_lo = r * stride;
        const size_t rec_hi = rec_lo + stride;
        const bool full_overwrite = (abs_off <= rec_lo && abs_off + size >= rec_hi);
        const bool dirty_vmm = (r < dev_dirty.size() && dev_dirty[r] != 0u);
        const bool need_pull = !full_overwrite && ((r < e->host_valid.size() && e->host_valid[r] == 0) || dirty_vmm);
        if (need_pull) {
            if (r < vmm_mapped_rec_cap && !b->parked) {
                kv_tier_memcpy_host_chunked_sync(b, e->host_cpu + rec_lo, e->vmm_ptr + rec_lo, stride, cudaMemcpyDeviceToHost);
            } else {
                std::memset(e->host_cpu + rec_lo, b->clear_val, stride);
            }
        }
    }
}

static void kv_tier_sync_and_disarm_all(kv_tier_buffer * b, kv_tier_tensor * e) {
    if (b->copy_stream != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(b->copy_stream));
    }
    if (b->stage_stream != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(b->stage_stream));
    }
    if (b->pf_stream != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(b->pf_stream));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    {
        std::lock_guard<std::mutex> slock(b->stage_mtx);
        b->stage_pending   = false;
        b->stage_owner_ctx = nullptr;
        b->ahead_layer     = -1;
        b->ahead_owner_ctx = nullptr;
    }
    {
        std::lock_guard<std::mutex> plock(b->pf_mtx);
        for (auto & t : b->tensors) {
            t->pf_pending   = false;
            t->pf_owner_ctx = nullptr;
            for (int s = 0; s < GGML_LSA_PREFETCH_SOURCES; ++s) {
                t->j3_issued[s] = false;
            }
        }
    }
    for (auto & t : b->tensors) {
        if (t->ahead_ctl_host != nullptr) {
            t->ahead_ctl_host[0] = 0;
            t->ahead_ctl_host[1] = int32_t(t->reset_launched);
            t->ahead_ctl_host[2] = int32_t(t->assign_launched);
        }
    }
    if (e) {
        e->mirror_valid = false;
    }
}

static void kv_tier_buf_set_tensor(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    if (size == 0) {
        return;
    }
    ggml_cuda_sj_kvarn_seal_keep_on_tensor_write(tensor, offset, size);
    auto * b = static_cast<kv_tier_buffer *>(buffer->context);
    auto * e = kv_tier_entry(tensor);
    ggml_cuda_set_device(b->device);
    kv_tier_sync_and_disarm_all(b, e);

    const uintptr_t tensor_off = e ? size_t(reinterpret_cast<uintptr_t>(tensor->data) - reinterpret_cast<uintptr_t>(e->vmm_ptr)) : 0;
    const size_t abs_off = tensor_off + offset;

    if (b->stage == GGML_KV_TIER_STAGE1_FULL_VRAM || !e || !e->host_cpu) {
        if (b->vmm && e) {
            const uint32_t need_g = std::min<uint32_t>(e->records,
                    uint32_t((abs_off + size + b->type->spec.record_stride - 1) / b->type->spec.record_stride));
            const uint32_t grow_g = std::max(b->stage1_mapped_groups, need_g);
            if (grow_g > b->stage1_mapped_groups) {
                if (!kv_tier_map_groups_impl(buffer, grow_g, nullptr, /*enforce_reserve=*/true)) {
                    GGML_LOG_WARN("%s: Stage 1 VMM growth to %u groups hit soft reserve guard; retrying without soft reserve\n",
                            __func__, grow_g);
                    if (!kv_tier_map_groups_impl(buffer, grow_g, nullptr, /*enforce_reserve=*/false)) {
                        GGML_ABORT("%s: failed to map Stage 1 VMM pages up to %u groups (OOM)", __func__, grow_g);
                    }
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(static_cast<char *>(tensor->data) + offset, data, size, cudaMemcpyHostToDevice));
        return;
    }

    const size_t stride = b->type->spec.record_stride;
    const size_t r0 = abs_off / stride;
    const size_t r1 = std::min<size_t>(e->records, (abs_off + size - 1) / stride + 1);

    std::vector<uint32_t> dev_dirty;
    if (b->stage == GGML_KV_TIER_STAGE2_CUTOVER) {
        if (!e->use_device_map && e->map.evac_dirty != nullptr) {
            dev_dirty.resize(e->records, 0u);
            CUDA_CHECK(cudaMemcpy(dev_dirty.data(), e->map.evac_dirty, e->records * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        } else if (e->use_device_map && e->map.evac_valid != nullptr) {
            // R2-B3: Reconcile device evac_valid BEFORE partial-record materialization so an in-place
            // CUDA seal written directly to host_dev is NEVER overwritten with stale VMM bytes!
            std::vector<uint32_t> dev_evac(e->records, 0u);
            CUDA_CHECK(cudaMemcpy(dev_evac.data(), e->map.evac_valid, e->records * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            for (size_t r = r0; r < r1 && r < e->host_valid.size(); ++r) {
                if (dev_evac[r] != 0u) {
                    e->host_valid[r] = 1;
                }
            }
        }
    }
    // H2: materialize untouched bytes of any partially overwritten unevacuated/dirty Stage 2 record first!
    kv_tier_materialize_partial_records(b, e, abs_off, size, dev_dirty);

    // Stage 2 / Stage 3: write authoritative bytes into pinned host master
    std::memcpy(e->host_cpu + abs_off, data, size);
    std::vector<uint32_t> tail_to_clear;
    for (size_t r = r0; r < r1; ++r) {
        if (r < e->host_valid.size()) {
            e->host_valid[r] = 1;
        }
        if (b->stage == GGML_KV_TIER_STAGE2_CUTOVER && b->in_place_codec &&
            r < e->vmm_table_live.size() && e->vmm_table_live[r] != 0) {
            tail_to_clear.push_back(uint32_t(r));
        }
        if (r < dev_dirty.size() && dev_dirty[r] != 0u && e->map.evac_dirty != nullptr) {
            uint32_t zero = 0u;
            CUDA_CHECK(cudaMemcpy(e->map.evac_dirty + r, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice));
        }
    }
    if (b->parked) {
        // the pages are gone: the host copy is the only one
    } else if (!e->use_device_map) {
        const uint32_t mapped_cap = std::min(e->records, std::max(e->evac_target, b->stage1_mapped_groups));
        const size_t mapped_bytes = size_t(mapped_cap) * stride;
        if (abs_off < mapped_bytes) {
            const size_t vmm_len = std::min(size, mapped_bytes - abs_off);
            CUDA_CHECK(cudaMemcpy(e->vmm_ptr + abs_off, data, vmm_len, cudaMemcpyHostToDevice));
        }
    } else {
        // B5: clear device tail table entries BEFORE allowing page reclamation!
        if (!tail_to_clear.empty()) {
            kv_tier_clear_tail_table_records(b, e, tail_to_clear);
        }
        kv_tier_refresh_written_range(b, e, abs_off, size);
    }
}

static void kv_tier_buf_get_tensor(
        ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    if (size == 0) {
        return;
    }
    auto * b = static_cast<kv_tier_buffer *>(buffer->context);
    auto * e = kv_tier_entry(tensor);
    ggml_cuda_set_device(b->device);
    kv_tier_sync_and_disarm_all(b, e);

    const uintptr_t tensor_off = e ? size_t(reinterpret_cast<uintptr_t>(tensor->data) - reinterpret_cast<uintptr_t>(e->vmm_ptr)) : 0;
    const size_t abs_off = tensor_off + offset;

    if (b->stage == GGML_KV_TIER_STAGE1_FULL_VRAM || !e || !e->host_cpu) {
        if (b->vmm && e) {
            const size_t mapped_bytes = size_t(e->head_pages) * b->vmm_page;
            if (abs_off >= mapped_bytes) {
                std::memset(data, b->clear_val, size);
                return;
            }
            if (abs_off + size > mapped_bytes) {
                const size_t in_len = mapped_bytes - abs_off;
                CUDA_CHECK(cudaMemcpy(data, static_cast<const char *>(tensor->data) + offset, in_len, cudaMemcpyDeviceToHost));
                std::memset(static_cast<char *>(data) + in_len, b->clear_val, size - in_len);
                return;
            }
        }
        CUDA_CHECK(cudaMemcpy(data, static_cast<const char *>(tensor->data) + offset, size, cudaMemcpyDeviceToHost));
        return;
    }
    if (b->stage == GGML_KV_TIER_STAGE3_HYBRID) {
        std::memcpy(data, e->host_cpu + abs_off, size);
        return;
    }
    // Stage 2 mid-cutover:
    // - In-place: check device evac_valid so any record re-sealed into host_dev is read from host_cpu.
    // - Repacked: check device evac_dirty so any record resealed into VMM after D2H is read from VMM (B4).
    std::vector<uint32_t> dev_evac;
    std::vector<uint32_t> dev_dirty;
    if (e->use_device_map && e->map.evac_valid != nullptr) {
        dev_evac.resize(e->records, 0u);
        CUDA_CHECK(cudaMemcpy(dev_evac.data(), e->map.evac_valid, e->records * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    }
    if (!e->use_device_map && e->map.evac_dirty != nullptr) {
        dev_dirty.resize(e->records, 0u);
        CUDA_CHECK(cudaMemcpy(dev_dirty.data(), e->map.evac_dirty, e->records * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    }
    const size_t stride = b->type->spec.record_stride;
    const uint32_t vmm_mapped_rec_cap = e->use_device_map
            ? e->evac_target
            : std::min(e->records, std::max(e->evac_target, b->stage1_mapped_groups));
    size_t pos = 0;
    while (pos < size) {
        const size_t cur = abs_off + pos;
        const size_t rec = cur / stride;
        const size_t end_rec = std::min(abs_off + size, (rec + 1) * stride);
        const size_t len = end_rec - cur;
        const bool dirty_vmm = (rec < dev_dirty.size() && dev_dirty[rec] != 0u);
        const bool in_host = !dirty_vmm &&
                             ((rec < e->host_valid.size() && e->host_valid[rec] != 0) ||
                              (rec < dev_evac.size() && dev_evac[rec] != 0u));
        if (in_host) {
            std::memcpy(static_cast<char *>(data) + pos, e->host_cpu + cur, len);
        } else if (rec < vmm_mapped_rec_cap && !b->parked) {
            CUDA_CHECK(cudaMemcpy(static_cast<char *>(data) + pos, e->vmm_ptr + cur, len, cudaMemcpyDeviceToHost));
        } else {
            std::memset(static_cast<char *>(data) + pos, b->clear_val, len);
        }
        pos += len;
    }
}

static void kv_tier_buf_memset_tensor(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    if (size == 0) {
        return;
    }
    ggml_cuda_sj_kvarn_seal_keep_on_tensor_write(tensor, offset, size);
    auto * b = static_cast<kv_tier_buffer *>(buffer->context);
    auto * e = kv_tier_entry(tensor);
    ggml_cuda_set_device(b->device);
    kv_tier_sync_and_disarm_all(b, e);

    const uintptr_t tensor_off = e ? size_t(reinterpret_cast<uintptr_t>(tensor->data) - reinterpret_cast<uintptr_t>(e->vmm_ptr)) : 0;
    const size_t abs_off = tensor_off + offset;

    if (b->stage == GGML_KV_TIER_STAGE1_FULL_VRAM || !e || !e->host_cpu) {
        if (b->vmm && e) {
            const uint32_t need_g = std::min<uint32_t>(e->records,
                    uint32_t((abs_off + size + b->type->spec.record_stride - 1) / b->type->spec.record_stride));
            const uint32_t grow_g = std::max(b->stage1_mapped_groups, need_g);
            if (grow_g > b->stage1_mapped_groups) {
                if (!kv_tier_map_groups_impl(buffer, grow_g, nullptr, /*enforce_reserve=*/true)) {
                    GGML_LOG_WARN("%s: Stage 1 VMM growth to %u groups hit soft reserve guard; retrying without soft reserve\n",
                            __func__, grow_g);
                    if (!kv_tier_map_groups_impl(buffer, grow_g, nullptr, /*enforce_reserve=*/false)) {
                        GGML_ABORT("%s: failed to map Stage 1 VMM pages up to %u groups (OOM)", __func__, grow_g);
                    }
                }
            }
        }
        CUDA_CHECK(cudaMemset(static_cast<char *>(tensor->data) + offset, value, size));
        return;
    }

    const size_t stride = b->type->spec.record_stride;
    const size_t r0 = abs_off / stride;
    const size_t r1 = std::min<size_t>(e->records, (abs_off + size - 1) / stride + 1);

    std::vector<uint32_t> dev_dirty;
    if (b->stage == GGML_KV_TIER_STAGE2_CUTOVER) {
        if (!e->use_device_map && e->map.evac_dirty != nullptr) {
            dev_dirty.resize(e->records, 0u);
            CUDA_CHECK(cudaMemcpy(dev_dirty.data(), e->map.evac_dirty, e->records * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        } else if (e->use_device_map && e->map.evac_valid != nullptr) {
            // R2-B3: Reconcile device evac_valid BEFORE partial-record materialization so an in-place
            // CUDA seal written directly to host_dev is NEVER overwritten with stale VMM bytes!
            std::vector<uint32_t> dev_evac(e->records, 0u);
            CUDA_CHECK(cudaMemcpy(dev_evac.data(), e->map.evac_valid, e->records * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            for (size_t r = r0; r < r1 && r < e->host_valid.size(); ++r) {
                if (dev_evac[r] != 0u) {
                    e->host_valid[r] = 1;
                }
            }
        }
    }
    // H2: materialize untouched bytes of any partially overwritten unevacuated/dirty Stage 2 record first!
    kv_tier_materialize_partial_records(b, e, abs_off, size, dev_dirty);

    std::memset(e->host_cpu + abs_off, value, size);
    std::vector<uint32_t> tail_to_clear;
    for (size_t r = r0; r < r1; ++r) {
        if (r < e->host_valid.size()) {
            e->host_valid[r] = 1;
        }
        if (b->stage == GGML_KV_TIER_STAGE2_CUTOVER && b->in_place_codec &&
            r < e->vmm_table_live.size() && e->vmm_table_live[r] != 0) {
            tail_to_clear.push_back(uint32_t(r));
        }
        if (r < dev_dirty.size() && dev_dirty[r] != 0u && e->map.evac_dirty != nullptr) {
            uint32_t zero = 0u;
            CUDA_CHECK(cudaMemcpy(e->map.evac_dirty + r, &zero, sizeof(uint32_t), cudaMemcpyHostToDevice));
        }
    }
    if (b->parked) {
        // the pages are gone: the host copy is the only one
    } else if (!e->use_device_map) {
        const uint32_t mapped_cap = std::min(e->records, std::max(e->evac_target, b->stage1_mapped_groups));
        const size_t mapped_bytes = size_t(mapped_cap) * stride;
        if (abs_off < mapped_bytes) {
            const size_t vmm_len = std::min(size, mapped_bytes - abs_off);
            CUDA_CHECK(cudaMemset(e->vmm_ptr + abs_off, value, vmm_len));
        }
    } else {
        if (!tail_to_clear.empty()) {
            kv_tier_clear_tail_table_records(b, e, tail_to_clear);
        }
        kv_tier_refresh_written_range(b, e, abs_off, size);
    }
}

static void kv_tier_buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_cuda_sj_kvarn_seal_keep_on_buffer_clear(buffer);
    auto * b = static_cast<kv_tier_buffer *>(buffer->context);
    b->clear_val = value;
    if (b->stage != GGML_KV_TIER_STAGE1_FULL_VRAM) {
        ggml_backend_cuda_kv_tier_reset_to_stage1(buffer, 0, nullptr);
    }
    if (b->vmm != nullptr) {
        ggml_cuda_elastic_clear(b->vmm, value);
    }
}

static const ggml_backend_buffer_i kv_tier_buffer_i = {
    /* .free_buffer     = */ kv_tier_buf_free,
    /* .get_base        = */ kv_tier_buf_base,
    /* .init_tensor     = */ kv_tier_buf_init_tensor,
    /* .memset_tensor   = */ kv_tier_buf_memset_tensor,
    /* .set_tensor      = */ kv_tier_buf_set_tensor,
    /* .get_tensor      = */ kv_tier_buf_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ kv_tier_buf_clear,
    /* .reset           = */ nullptr,
};

static bool kv_tier_detect_linux_headless() {
#if defined(__linux__)
    const char * disp = std::getenv("DISPLAY");
    const char * way  = std::getenv("WAYLAND_DISPLAY");
    if ((disp && disp[0]) || (way && way[0])) {
        return false;
    }
    DIR * dir = opendir("/sys/class/drm");
    if (!dir) {
        return false;
    }
    bool saw_connector    = false;
    bool all_disconnected = true;
    while (struct dirent * ent = readdir(dir)) {
        if (std::strncmp(ent->d_name, "card", 4) != 0 || std::strchr(ent->d_name, '-') == nullptr) {
            continue;
        }
        char path[320];
        std::snprintf(path, sizeof(path), "/sys/class/drm/%s/status", ent->d_name);
        FILE * f = std::fopen(path, "r");
        char buf[32] = {};
        const bool ok_read = f && std::fgets(buf, sizeof(buf), f) != nullptr;
        if (f) {
            std::fclose(f);
        }
        if (!ok_read || std::strncmp(buf, "disconnected", 12) != 0) {
            all_disconnected = false;
            break;
        }
        saw_connector = true;
    }
    closedir(dir);
    return saw_connector && all_disconnected;
#else
    return false;
#endif
}

// R5-M5: Return bool so an unavailable cudaMemGetInfo probe FAILS CLOSED instead of silently bypassing boot cap!
static bool kv_tier_compute_default_hard_reserve(int device, int physical, size_t & reserve_out, size_t & free_out) {
    ggml_cuda_set_device(device);
    size_t dfree = 0, dtotal = 0;
    if (ggml_cuda_mem_get_info_capped(&dfree, &dtotal) != cudaSuccess || dtotal == 0) {
        (void) cudaGetLastError();
        reserve_out = 0;
        free_out    = 0;
        return false;
    }
    ggml_cuda_win_nvml_clamp_free(physical, &dfree);
    constexpr size_t MiB = size_t(1) << 20;
    const char * hl = std::getenv("LLAMA_KV_TIER_HEADLESS");
    const bool headless = (hl && hl[0]) ? (std::atoi(hl) != 0) : kv_tier_detect_linux_headless();
    const char * res_env = std::getenv("LLAMA_KV_TIER_RESERVE_MIB");
    const long long parsed_res = (res_env && res_env[0]) ? std::strtoll(res_env, nullptr, 10) : 0ll;
    const size_t env_res = parsed_res > 0 ? (size_t(parsed_res) * MiB) : (headless ? (500u * MiB) : (512u * MiB));
    size_t hard = env_res;
    if (dtotal >= 20480u * MiB && dtotal <= 26624u * MiB) {
        // 24 GB-class card (e.g. RTX 3090 / 3090 Ti / 4090): hard cap = 23,552 MiB
        const size_t cap_floor = dtotal > 23552u * MiB ? (dtotal - 23552u * MiB) : 0u;
        hard = std::max(hard, cap_floor);
    } else {
        // Small cards (8/10/12/16 GB) and >24 GB cards (32/48/80 GB): headed 1,024 MiB, headless 500 MiB
        const size_t std_floor = headless ? (500u * MiB) : (1024u * MiB);
        hard = std::max(hard, std_floor);
    }
    reserve_out = hard;
    free_out    = dfree;
    return true;
}

static size_t kv_tier_calc_boot_map_bytes(
        size_t size, size_t page, bool has_first,
        const std::vector<size_t> & off, const std::vector<size_t> & len) {
    const size_t aligned_total = std::max(page, align_up(size, page));
    if (!has_first) {
        return aligned_total;
    }
    const size_t total_pages = aligned_total / page;
    std::vector<uint8_t> mark(total_pages, 0);
    size_t n_pages = 0;
    for (size_t i = 0; i < off.size() && i < len.size(); ++i) {
        if (len[i] == 0) {
            continue;
        }
        const size_t lo = off[i] / page;
        const size_t hi = std::min(total_pages - 1, (off[i] + len[i] - 1) / page);
        for (size_t p = lo; p <= hi && p < total_pages; ++p) {
            if (!mark[p]) {
                mark[p] = 1;
                ++n_pages;
            }
        }
    }
    return n_pages * page;
}

static ggml_backend_buffer_t kv_tier_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    auto * t = static_cast<kv_tier_type *>(buft->context);
    auto b = std::make_unique<kv_tier_buffer>();
    b->device         = t->device;
    b->physical       = t->physical;
    b->type           = t;
    b->vmm_page       = t->vmm_page;
    b->stage          = GGML_KV_TIER_STAGE1_FULL_VRAM;
    b->in_place_codec = is_inplace_spec(t->spec);

    // Always consume any thread-local first_ranges armed for this allocation.
    // When t_kv_tier_defer_boot_map is armed (Meta multi-card n == -2), force 0-page initial boot for THIS
    // card's simple buffer while keeping the deferred flag armed for remaining cards in the Meta allocation.
    const bool has_first = t_kv_tier_defer_boot_map ? true : t_kv_tier_first_set;
    std::vector<size_t> first_off = t_kv_tier_defer_boot_map ? std::vector<size_t>{} : std::move(t_kv_tier_first_off);
    std::vector<size_t> first_len = t_kv_tier_defer_boot_map ? std::vector<size_t>{} : std::move(t_kv_tier_first_len);
    t_kv_tier_first_set = false;
    t_kv_tier_first_off.clear();
    t_kv_tier_first_len.clear();

    if (size == 0) {
        ggml_cuda_elastic_first_ranges(nullptr, nullptr, -1);
        return ggml_backend_buffer_init(buft, kv_tier_buffer_i, b.release(), size);
    }

    // R4-H3 + R5-M5: Compute hard VRAM reserve AND exact initial physical boot-page requirement BEFORE
    // calling ggml_cuda_elastic_create()! Fail CLOSED if cudaMemGetInfo fails!
    size_t dfree = 0;
    const size_t boot_map_bytes = kv_tier_calc_boot_map_bytes(size, t->vmm_page, has_first, first_off, first_len);
    if (!kv_tier_compute_default_hard_reserve(t->device, t->physical, b->hard_reserve_bytes, dfree)) {
        ggml_cuda_elastic_first_ranges(nullptr, nullptr, -1);
        GGML_LOG_ERROR("%s: [KV-TIER] boot VMM allocation rejected (fail-closed: cudaMemGetInfo failed on device %d)\n",
                __func__, t->device);
        return nullptr;
    }
    // Tight-card Stage 1 boot calibration: when the desktop / weights already occupy most of VRAM on a small card
    // (dfree < nominal 1,024 MiB reserve + the pages mapped at boot: a small first prefix, or the whole of a cache that
    // is mapped whole), calibrate the boot reserve smoothly (matching
    // llama_kv_tier_calibrate_triggers) unless the user explicitly pinned LLAMA_KV_TIER_RESERVE_MIB; attach() and
    // post-load baseline reconciliation immediately sync the authoritative runtime reserve right after alloc.
    if (boot_map_bytes > 0 && std::getenv("LLAMA_KV_TIER_RESERVE_MIB") == nullptr &&
        (dfree < b->hard_reserve_bytes || (dfree - b->hard_reserve_bytes) < boot_map_bytes)) {
        constexpr size_t k_boot_min_res = size_t(128) << 20;
        constexpr size_t k_boot_cap_res = size_t(320) << 20;
        if (dfree >= boot_map_bytes + k_boot_min_res) {
            const size_t cal_res = std::min(b->hard_reserve_bytes, std::min(k_boot_cap_res, dfree - boot_map_bytes));
            GGML_LOG_INFO("%s: [KV-TIER] tight-VRAM boot calibration on dev %d: boot reserve %.1f -> %.1f MiB "
                    "(free=%.1f MiB, boot_map=%.1f MiB)\n",
                    __func__, t->device,
                    double(b->hard_reserve_bytes) / (1024.0 * 1024.0),
                    double(cal_res) / (1024.0 * 1024.0),
                    double(dfree) / (1024.0 * 1024.0),
                    double(boot_map_bytes) / (1024.0 * 1024.0));
            b->hard_reserve_bytes = cal_res;
        }
    }
    if (boot_map_bytes > 0 &&
        (dfree < b->hard_reserve_bytes || (dfree - b->hard_reserve_bytes) < boot_map_bytes)) {
        ggml_cuda_elastic_first_ranges(nullptr, nullptr, -1);
        GGML_LOG_ERROR("%s: [KV-TIER] boot VMM allocation (+%.1f MiB) rejected by hard VRAM reserve (free=%.1f MiB, reserve=%.1f MiB)\n",
                __func__, double(boot_map_bytes) / (1024.0 * 1024.0),
                double(dfree) / (1024.0 * 1024.0), double(b->hard_reserve_bytes) / (1024.0 * 1024.0));
        return nullptr;
    }
    if (has_first) {
        ggml_cuda_elastic_first_ranges(first_off.data(), first_len.data(), int(first_off.size()));
    } else {
        ggml_cuda_elastic_first_ranges(nullptr, nullptr, -1);
    }

    void * base = nullptr;
    b->vmm = ggml_cuda_elastic_create(t->device, t->physical, size, &base);
    if (b->vmm == nullptr || base == nullptr) {
        GGML_LOG_ERROR("%s: CUDA VMM allocation of %.1f MiB on device %d failed\n",
                __func__, double(size) / (1024.0 * 1024.0), t->device);
        return nullptr;
    }
    b->vmm_base = base;
    b->vmm_size = align_up(size, ggml_cuda_elastic_page(b->vmm));
    b->vmm_page = ggml_cuda_elastic_page(b->vmm);
    auto * raw_b = b.release();
    {
        std::lock_guard<std::mutex> lock(g_kv_tier_buffers_mutex);
        g_kv_tier_buffers.push_back(raw_b);
    }
    return ggml_backend_buffer_init(buft, kv_tier_buffer_i, raw_b, size);
}

static size_t kv_tier_buft_alignment(ggml_backend_buffer_type_t buft) {
    return static_cast<kv_tier_type *>(buft->context)->vmm_page;
}

static size_t kv_tier_buft_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    const size_t page = static_cast<kv_tier_type *>(buft->context)->vmm_page;
    return align_up(ggml_nbytes(tensor), page);
}

static bool kv_tier_buft_is_host(ggml_backend_buffer_type_t) {
    return false;
}

static int kv_tier_device_from_dev(ggml_backend_dev_t dev) {
    if (!dev) {
        return -1;
    }
    const int n = ggml_backend_cuda_get_device_count();
    for (int i = 0; i < n; ++i) {
        if (ggml_backend_buft_get_device(ggml_backend_cuda_buffer_type(i)) == dev) {
            return i;
        }
    }
    return -1;
}

static bool kv_tier_probe_vmm_device(int device, int & physical_out, size_t & page_out) {
#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    int vmm_supported = 0;
    CUdevice cu_dev = 0;
    ggml_cuda_set_device(device);
    if (cuDeviceGet(&cu_dev, device) != CUDA_SUCCESS) {
        return false;
    }
    if (cuDeviceGetAttribute(&vmm_supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu_dev) != CUDA_SUCCESS ||
        vmm_supported == 0) {
        return false;
    }
    CUmemAllocationProp prop = {};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = int(cu_dev);
    size_t gran = 0;
    if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS || gran == 0) {
        return false;
    }
    physical_out = int(cu_dev);
    page_out     = gran;
    return true;
#else
    GGML_UNUSED(device);
    physical_out = 0;
    page_out     = 0;
    return false;
#endif
}

} // anonymous namespace

// ============================================================================
// Public API Implementations
// ============================================================================

bool ggml_backend_cuda_kv_tier_vmm_available(ggml_backend_dev_t dev) {
    const int device = kv_tier_device_from_dev(dev);
    if (device < 0) {
        return false;
    }
    int physical = 0;
    size_t page  = 0;
    return kv_tier_probe_vmm_device(device, physical, page);
}

void ggml_backend_cuda_kv_tier_first_ranges(const size_t * off, const size_t * len, int n) {
    // H1: n == -2 arms persistent 0-page deferred boot across every simple buffer of a Meta allocation;
    // n == -1 disarms both deferred boot and one-shot first_ranges.
    if (n == -2) {
        t_kv_tier_defer_boot_map = true;
        t_kv_tier_first_set      = false;
        t_kv_tier_first_off.clear();
        t_kv_tier_first_len.clear();
        ggml_cuda_elastic_first_ranges(nullptr, nullptr, -1);
        return;
    }
    if (n < 0) {
        t_kv_tier_defer_boot_map = false;
    }
    // R4-H3: Snapshot on calling thread so kv_tier_buft_alloc enforces hard_reserve_bytes BEFORE
    // forwarding to ggml_cuda_elastic_first_ranges() and mapping physical VMM pages!
    t_kv_tier_first_set = (n >= 0);
    t_kv_tier_first_off.assign(off, off + (n > 0 ? n : 0));
    t_kv_tier_first_len.assign(len, len + (n > 0 ? n : 0));
    if (n < 0) {
        ggml_cuda_elastic_first_ranges(nullptr, nullptr, -1);
    }
}

ggml_backend_buffer_type_t ggml_backend_cuda_kv_tier_buffer_type(
        ggml_backend_dev_t dev, const ggml_kv_tier_spec * spec) {
    if (!dev || !spec) {
        return nullptr;
    }
    constexpr size_t k_max_record_stride = size_t(256) << 20; // R10-M1: keeps every single record <= 256 MiB non-urgent budget cap
    if (spec->unit_cells == 0 || spec->record_cells == 0 ||
        (spec->record_cells % spec->unit_cells) != 0 ||
        spec->heads_local == 0 || spec->record_stride == 0 ||
        spec->record_stride > k_max_record_stride ||
        (spec->record_stride % spec->heads_local) != 0 ||
        (spec->record_stride % 16) != 0 ||
        spec->unit_head_bytes == 0 ||
        (spec->ptr_tag != 2 && spec->ptr_tag != 3)) {
        return nullptr;
    }
    const int device = kv_tier_device_from_dev(dev);
    if (device < 0) {
        return nullptr;
    }
    int physical = 0;
    size_t page  = 0;
    if (!kv_tier_probe_vmm_device(device, physical, page)) {
        return nullptr;
    }

    static std::mutex mutex;
    static std::vector<std::unique_ptr<kv_tier_type>> types;
    std::lock_guard<std::mutex> lock(mutex);
    for (const auto & t : types) {
        if (t->device == device &&
            t->spec.unit_cells      == spec->unit_cells &&
            t->spec.record_cells    == spec->record_cells &&
            t->spec.heads_local     == spec->heads_local &&
            t->spec.record_stride   == spec->record_stride &&
            t->spec.unit_head_bytes == spec->unit_head_bytes &&
            t->spec.meta_head_bytes == spec->meta_head_bytes &&
            t->spec.ptr_tag         == spec->ptr_tag &&
            t->spec.allow_stage     == spec->allow_stage) {
            return &t->buft;
        }
    }

    auto t = std::make_unique<kv_tier_type>();
    t->spec     = *spec;
    t->device   = device;
    t->physical = physical;
    t->vmm_page = page;
    t->name     = "CUDA_KV_Tier_" + std::to_string(device) +
                  "_u" + std::to_string(spec->unit_cells) +
                  "_h" + std::to_string(spec->heads_local) +
                  "_s" + std::to_string(spec->record_stride);
    t->buft = {
        /* .iface = */ {
            /* .get_name       = */ kv_tier_buft_name,
            /* .alloc_buffer   = */ kv_tier_buft_alloc,
            /* .alloc_buffer_n = */ nullptr,
            /* .get_alignment  = */ kv_tier_buft_alignment,
            /* .get_max_size   = */ nullptr,
            /* .get_alloc_size = */ kv_tier_buft_alloc_size,
            /* .get_alloc_size_n = */ nullptr,
            /* .is_host        = */ kv_tier_buft_is_host,
        },
        /* .device  = */ dev,
        /* .context = */ t.get(),
    };
    auto * res = &t->buft;
    types.push_back(std::move(t));
    return res;
}

// Compare alloc_buffer (unique per buffer type) rather than get_name so MSVC /OPT:ICF
// cannot fold kv_tier_buft_name with another buffer type's identical c_str() getter.
bool ggml_cuda_kv_tier_is_buft(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && buft->iface.alloc_buffer == kv_tier_buft_alloc;
}

bool ggml_cuda_kv_tier_buft_is_tiered(ggml_backend_buffer_type_t buft) {
    if (!ggml_cuda_kv_tier_is_buft(buft)) {
        return false;
    }
    return static_cast<const kv_tier_type *>(buft->context)->active_tiered_buffers.load(std::memory_order_acquire) > 0u;
}

bool ggml_cuda_kv_tier_is_tensor(const ggml_tensor * tensor) {
    return kv_tier_entry(tensor) != nullptr;
}

static int kv_tier_strips_mode() {
    static const int mode = [] {
        const char * s = getenv("GGML_CUDA_AMP_SJ_TIER");
        return ggml_defaults_legacy() ? 0 : s == nullptr || *s == '\0' ? 1 : atoi(s);
    }();
    return mode;
}

static kv_tier_buffer * kv_tier_buf_from_tensor(const ggml_tensor * tensor) {
    if (!tensor) {
        return nullptr;
    }
    while (tensor->view_src) {
        tensor = tensor->view_src;
    }
    if (!tensor->buffer || !ggml_cuda_kv_tier_is_buft(tensor->buffer->buft)) {
        return nullptr;
    }
    return static_cast<kv_tier_buffer *>(tensor->buffer->context);
}

// At the start of Stage 3. Without the memory the attention goes on asking for its strips before it runs
static void kv_tier_want_alloc(kv_tier_buffer * b, const ggml_kv_tier_spec & spec) {
    if ((kv_tier_strips_mode() & 2) == 0 || spec.unit_cells != GGML_LSA_STRIP_CELLS || spec.record_cells != 128 || spec.meta_head_bytes != GGML_QSA_META_HEAD_BYTES ||
            b->stage_units != 0 || b->want_buf != nullptr) {
        return;
    }
    size_t units = 0;
    for (const auto & e : b->tensors) {
        units += e->total_units;
    }
    const size_t n = b->tensors.size();
    int32_t * flags_dev = nullptr;
    if (units == 0 || cudaMalloc(&b->want_buf, units) != cudaSuccess) {
        b->want_buf = nullptr;
        return;
    }
    if (cudaHostAlloc((void **) &b->want_flags, n*sizeof(int32_t), cudaHostAllocMapped) != cudaSuccess) {
        CUDA_CHECK(cudaFree(b->want_buf));
        b->want_buf   = nullptr;
        b->want_flags = nullptr;
        return;
    }
    CUDA_CHECK(cudaHostGetDevicePointer((void **) &flags_dev, b->want_flags, 0));
    CUDA_CHECK(cudaMemset(b->want_buf, 0, units));
    memset(b->want_flags, 0, n*sizeof(int32_t));
    size_t at = 0;
    for (size_t i = 0; i < n; ++i) {
        kv_tier_tensor & e = *b->tensors[i];
        e.want          = b->want_buf + at;
        e.want_flag     = b->want_flags + i;
        e.want_flag_dev = flags_dev + i;
        e.want_wait     = 1;
        e.want_left     = 0;
        at += e.total_units;
    }
}

bool ggml_cuda_kv_tier_strips_of(const ggml_backend_cuda_context & ctx, const ggml_tensor * body, const int heads, ggml_cuda_kv_tier_strips * out) {
    const kv_tier_tensor * e = kv_tier_entry(body);
    kv_tier_buffer *       b = e ? kv_tier_buf_from_tensor(body) : nullptr;
    if (b == nullptr || !e->use_device_map || e->want == nullptr || b->device != ctx.device || b->stage != GGML_KV_TIER_STAGE3_HYBRID || body->data != e->vmm_ptr ||
            (int) e->map.base.heads != heads || (b->want_ctx != nullptr && b->want_ctx != &ctx)) {
        return false;
    }
    if (out != nullptr) {
        b->want_ctx = &ctx;
        *out = { e->device_map, e->want, e->want_flag_dev };
    }
    return true;
}

// Before a graph: the strips that the graphs before it had to read in host memory get slots
static void kv_tier_want_serve(ggml_backend_cuda_context & ctx, kv_tier_buffer * b) {
    for (auto & e : b->tensors) {
        if (e->want == nullptr) {
            continue;
        }
        if (e->want_left > 0) {
            --e->want_left;
            continue;
        }
        volatile int32_t * flag = e->want_flag;
        if (*flag == 0) {
            e->want_wait = 1;
            continue;
        }
        *flag = 0;
        const uint32_t n_blocks = std::min((e->total_units + 255u)/256u, 256u);
        kv_tier_begin_epoch_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
        kv_tier_mark_wanted_kernel<<<n_blocks, 256, 0, ctx.stream()>>>(e->device_map, e->want, e->total_units);
        kv_tier_assign_clock_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
        kv_tier_copy_assigned_kernel<<<dim3(128, e->map.base.heads), 128, 0, ctx.stream()>>>(e->device_map);
        CUDA_CHECK(cudaGetLastError());
        e->want_left = e->want_wait - 1;
        e->want_wait = std::min(2*e->want_wait, 64u);
    }
}

bool ggml_cuda_kv_tier_prompt_strips() {
    return (kv_tier_strips_mode() & 4) != 0;
}

int ggml_cuda_kv_tier_direct_device(const ggml_tensor * body) {
    while (body != nullptr && body->view_src) {
        body = body->view_src;
    }
    if (body == nullptr || body->buffer == nullptr) {
        return -1;
    }
    const kv_tier_tensor * e = kv_tier_entry(body);
    if (e == nullptr) {
        return ggml_cuda_q8p_buffer_device(body->buffer);
    }
    const auto * b = static_cast<const kv_tier_buffer *>(body->buffer->context);
    return (kv_tier_strips_mode() & 1) != 0 && b->stage == GGML_KV_TIER_STAGE1_FULL_VRAM && !e->use_device_map ? b->device : -1;
}

bool ggml_cuda_kv_tier_is_active_strip(const ggml_tensor * body) {
    const auto * e = kv_tier_entry(body);
    if (!e || !e->use_device_map) {
        return false;
    }
    return e->map.base.cells == GGML_LSA_STRIP_CELLS && e->map.meta_head_bytes == GGML_QSA_META_HEAD_BYTES;
}

const char * ggml_cuda_kv_tier_body(const ggml_tensor * body) {
    if (!body) {
        return nullptr;
    }
    const auto * e = kv_tier_entry(body);
    if (!e || !e->use_device_map || !e->device_map) {
        return static_cast<const char *>(body->data);
    }
    const ggml_tensor * root = body;
    while (root->view_src) root = root->view_src;
    const auto * b = static_cast<const kv_tier_buffer *>(root->buffer->context);
    const uintptr_t tag = uintptr_t(b->type->spec.ptr_tag & 3u);
    return reinterpret_cast<const char *>(reinterpret_cast<uintptr_t>(e->device_map) | tag);
}

uint8_t * ggml_cuda_kv_tier_seal_output(const ggml_tensor * dst) {
    if (!dst) {
        return nullptr;
    }
    const auto * e = kv_tier_entry(dst);
    if (!e || !e->use_device_map || !e->host_dev) {
        return static_cast<uint8_t *>(dst->data);
    }
    const size_t view_off = dst->view_src ? dst->view_offs : 0;
    return const_cast<uint8_t *>(reinterpret_cast<const uint8_t *>(e->host_dev) + view_off);
}

const int32_t * ggml_cuda_kv_tier_table(const ggml_tensor * body, uint32_t * records) {
    const auto * e = kv_tier_entry(body);
    if (!e || !e->use_device_map || e->map.base.cells != GGML_LSA_PAGE_CELLS) {
        return nullptr;
    }
    if (records) {
        *records = e->records;
    }
    return e->map.base.table;
}

uint64_t ggml_cuda_kv_tier_generation() {
    return g_kv_tier_gen.load(std::memory_order_acquire);
}

bool ggml_cuda_kv_tier_graph_matches(const void * graph_ptr, const void * instance_ptr, bool update) {
    const uint64_t cur = g_kv_tier_gen.load(std::memory_order_acquire);
    if (cur == 0ULL && g_kv_tier_active_buffers.load(std::memory_order_relaxed) == 0u) {
        return true; // Fast path: zero tiered cutovers have occurred (1 atomic load)
    }
    std::lock_guard<std::mutex> lock(g_kv_tier_graph_mutex);
    if (g_kv_tier_graph_stamps.size() > 4096) {
        g_kv_tier_graph_stamps.clear();
    }
    if (instance_ptr == nullptr) {
        // Brand-new / uncaptured warmup graph: record current generation so warmup finishes cleanly.
        if (update) {
            g_kv_tier_graph_stamps[graph_ptr] = cur;
            return true;
        }
        return false;
    }
    auto it = g_kv_tier_graph_stamps.find(graph_ptr);
    const bool matches = (it != g_kv_tier_graph_stamps.end() && it->second == cur);
    if (update) {
        g_kv_tier_graph_stamps[graph_ptr] = cur;
    }
    return matches;
}

// R4-M7: Bypass CUDA graph capture/replay ONLY while a repacked buffer touched by `cgraph` is in
// transient Stage 2 D2H drain. Stage 1 and Stage 3 run full CUDA graphs with 1 single cutover bump!
bool ggml_cuda_kv_tier_bypass_graph(int device, const ggml_cgraph * cgraph) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    if (g_kv_tier_repacked_s2_dev[device].load(std::memory_order_acquire) == 0u) {
        return false; // 1 atomic load fast path in Stage 1 and Stage 3
    }
    if (!cgraph) {
        return true;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (!node) continue;
        auto check_t = [&](const ggml_tensor * t) -> bool {
            if (!t) return false;
            while (t->view_src) t = t->view_src;
            if (!t->buffer || !ggml_cuda_kv_tier_is_buft(t->buffer->buft)) return false;
            const auto * b = static_cast<const kv_tier_buffer *>(t->buffer->context);
            return b && b->device == device && b->repacked_s2_counted;
        };
        if (check_t(node)) return true;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (check_t(node->src[s])) return true;
        }
    }
    return false;
}

// Launch Stage 3 shared staging copy either asynchronously on event-ordered stage_stream (overlapping with
// hot-slot copy on ctx.stream()) when outside CUDA graph capture, or directly on ctx.stream() during capture (H7).
// R4-B1: Strictly guarded by b->stage_mtx and scoped to stage_owner_ctx == &ctx.
static void kv_tier_launch_staged_copy(
        ggml_backend_cuda_context & ctx, kv_tier_buffer * b, kv_tier_tensor * e) {
    if (!e || !e->device_map || e->map.base.stage_n == 0) {
        return;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap));
    if (cap == cudaStreamCaptureStatusNone && b && b->stage_stream && b->prep_ready_ev && b->stage_done_ev) {
        std::lock_guard<std::mutex> slock(b->stage_mtx);
        if (!b->stage_pending || b->stage_owner_ctx == &ctx) {
            CUDA_CHECK(cudaEventRecord(b->prep_ready_ev, ctx.stream()));
            CUDA_CHECK(cudaStreamWaitEvent(b->stage_stream, b->prep_ready_ev, 0));
            kv_tier_copy_staged_kernel<<<dim3(128, e->map.base.heads), 128, 0, b->stage_stream>>>(e->device_map);
            CUDA_CHECK(cudaEventRecord(b->stage_done_ev, b->stage_stream));
            b->stage_pending   = true;
            b->stage_owner_ctx = &ctx;
            return;
        }
    }
    kv_tier_copy_staged_kernel<<<dim3(128, e->map.base.heads), 128, 0, ctx.stream()>>>(e->device_map);
}

// Fixed grid, so it can be captured. No launch at all with probation off.
static void kv_tier_launch_probation_save(cudaStream_t stream, const kv_tier_tensor * e, bool from_stage) {
    if (e->map.prob.n == 0 || (from_stage && e->map.base.stage_n == 0)) {
        return;
    }
    kv_tier_probation_save_kernel<<<dim3(128, e->map.base.heads), 128, 0, stream>>>(e->device_map, from_stage ? 1 : 0);
}

static void kv_tier_pf_join_locked(cudaStream_t stream, kv_tier_tensor * e, const ggml_backend_cuda_context * ctx) {
    if (!e || !e->pf_pending || !e->pf_done_ev) {
        return;
    }
    if (ctx != nullptr && e->pf_owner_ctx != nullptr && e->pf_owner_ctx != ctx) {
        return;
    }
    CUDA_CHECK(cudaStreamWaitEvent(stream, e->pf_done_ev, 0));
    e->pf_pending   = false;
    e->pf_owner_ctx = nullptr;
    for (int s = 0; s < GGML_LSA_PREFETCH_SOURCES; ++s) {
        e->j3_issued[s] = false;
    }
}

void ggml_cuda_kv_tier_join(ggml_backend_cuda_context & ctx, const ggml_tensor * body) {
    auto * b = kv_tier_buf_from_tensor(body);
    auto * e = kv_tier_entry(body);
    if (!b) {
        return;
    }
    // Predictive look-ahead prefetch join MUST run even during CUDA graph capture to form a valid fork-join DAG!
    if (e && e->pf_done_ev) {
        std::lock_guard<std::mutex> plock(b->pf_mtx);
        kv_tier_pf_join_locked(ctx.stream(), e, &ctx);
    }
    if (!b->stage_done_ev) {
        return;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap));
    if (cap != cudaStreamCaptureStatusNone) {
        return;
    }
    std::lock_guard<std::mutex> slock(b->stage_mtx);
    // R5-M1: Check context ownership BEFORE cudaStreamWaitEvent so a foreign context NEVER waits on another context's event!
    if (!b->stage_pending || (b->stage_owner_ctx != nullptr && b->stage_owner_ctx != &ctx)) {
        return;
    }
    CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), b->stage_done_ev, 0));
    b->stage_pending   = false;
    b->stage_owner_ctx = nullptr;
}

void ggml_cuda_kv_tier_refresh(ggml_backend_cuda_context & ctx, const ggml_tensor * body) {
    auto * e = kv_tier_entry(body);
    auto * b = kv_tier_buf_from_tensor(body);
    if (!e || !b || !e->device_map) {
        return; // Stage 1: immediate host no-op
    }
    // Wait for any in-flight look-ahead prefetch on this layer before modifying its hot slots/meta!
    if (e->use_device_map && e->pf_done_ev) {
        std::lock_guard<std::mutex> plock(b->pf_mtx);
        kv_tier_pf_join_locked(ctx.stream(), e, &ctx);
    }
    const auto * desc = body->src[2];
    const int max_records = ggml_get_op_params_i32(body, 5);
    if (!desc || max_records <= 0) {
        return;
    }
    if (!e->use_device_map) {
        // B4: Stage 2 repacked codec — seals still land in VMM; mark resealed records dirty so
        // step_cutover() re-evacuates them before Stage 3 commits!
        if (b->stage == GGML_KV_TIER_STAGE2_CUTOVER && e->map.evac_dirty != nullptr) {
            const uint32_t nblk = uint32_t((max_records + 255) / 256);
            kv_tier_mark_dirty_vmm_kernel<<<nblk, 256, 0, ctx.stream()>>>(
                    e->device_map, static_cast<const int32_t *>(desc->data), 0, int(e->records));
            CUDA_CHECK(cudaGetLastError());
        }
        return;
    }
    kv_tier_refresh_kernel<<<dim3(uint32_t(max_records), e->map.base.heads), 128, 0, ctx.stream()>>>(
            e->device_map, static_cast<const int32_t *>(desc->data), 0, int(e->records));
    CUDA_CHECK(cudaGetLastError());
}

// R3-H4 + R6-M1: Scatter persistent logical unit scores (already reduced into meta_pool inside ingest_scores())
// into physical unit_imp[] inside prepare_* using the scheduler-managed device-local `dev_desc`!
// For QSA pool-coordinate mode (multi-user or single-user with pool_idxs), filters by `stream_row_mask` and
// preserves `has_logical_scores` across all stream FA nodes in the same ubatch!
static void kv_tier_flush_paged_scores(
        ggml_backend_cuda_context & ctx, kv_tier_tensor * e, const int32_t * dev_desc,
        uint32_t stream_row_mask = 0xFFFFFFFFu) {
    if (!e || !dev_desc || !e->has_logical_scores || !e->logical_unit_imp || !e->map.unit_imp) {
        return;
    }
    const uint32_t n_blocks = std::max<uint32_t>(1u, (e->total_units + 255u) / 256u);
    if (e->logical_scores_pool_mode && e->logical_pool_cell && e->logical_pool_mask &&
        e->logical_pool_count && e->logical_pool_cap > 0u) {
        kv_tier_zero_desc_imp_kernel<<<n_blocks, 256, 0, ctx.stream()>>>(
                e->map.unit_imp, e->total_units, e->map.base.cells, e->map.base.group, e->records, dev_desc);
        const uint32_t p_blocks = std::max<uint32_t>(1u, (e->logical_pool_cap + 255u) / 256u);
        kv_tier_scatter_qsa_pool_scores_kernel<<<p_blocks, 256, 0, ctx.stream()>>>(
                e->map.unit_imp, e->logical_unit_imp, e->logical_pool_cell, e->logical_pool_mask,
                e->logical_pool_count, e->logical_pool_cap, e->total_units,
                e->map.base.cells, e->map.base.group, e->records, dev_desc,
                stream_row_mask, e->logical_score_unit_cells);
        CUDA_CHECK(cudaGetLastError());
        // Keep has_logical_scores true so all sibling per-stream FA nodes in this ubatch scatter their own slices!
        return;
    }
    kv_tier_scatter_paged_scores_kernel<<<n_blocks, 256, 0, ctx.stream()>>>(
            e->map.unit_imp, e->logical_unit_imp, e->total_units,
            e->map.base.cells, e->map.base.group, e->records, dev_desc);
    CUDA_CHECK(cudaGetLastError());
    e->has_logical_scores = false;
}

void ggml_cuda_kv_tier_prepare_qsa(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    if (!dst || !dst->src[5] || !dst->src[6]) {
        return;
    }
    auto * e = kv_tier_entry(dst->src[5]);
    auto * b = kv_tier_buf_from_tensor(dst->src[5]);
    if (!e || !e->use_device_map || !e->device_map) {
        return; // Stage 1: immediate host no-op
    }
    const int queries = int(dst->src[0]->ne[1]);
    if (e->map.base.cells == GGML_LSA_STRIP_CELLS) {
        // strips resolve later, inside the stream kernel's launcher, and only there: every other wide reader uses the host master
        e->strip_bypass_open = queries > 8;
    }
    if (queries > 8 && e->map.base.cells != GGML_LSA_PAGE_CELLS) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap));
        kv_tier_record_bypass(ctx, cap, e, 1);
    }
    if (e->map.base.cells != GGML_QSA_PAGE_CELLS) {
        return;
    }
    const auto * mask    = dst->src[3];
    const auto * ids     = dst->src[7];
    const auto * kv_rows = ggml_flash_attn_ext_get_kv_rows(dst);
    const auto * counts  = ggml_flash_attn_ext_get_kv_rows_counts(dst);
    const int n_slices   = std::max<int>(1, int(dst->src[0]->ne[3]));
    const bool use_kv_rows = (!ids && kv_rows != nullptr && kv_rows->type == GGML_TYPE_I32 && kv_rows->data != nullptr);
    if (queries > 8 || (!use_kv_rows && (!ids || !mask))) {
        CUDA_CHECK(cudaMemsetAsync(e->map.base.ctl + 3, 0, sizeof(uint32_t), ctx.stream()));
        return;
    }
    int mask_kind = 0;
    int mask_n    = mask ? int(mask->ne[0]) : 0;
    const ggml_tensor * resolve_ids = ids;
    if (!use_kv_rows && mask->type == GGML_TYPE_I32) {
        mask_n = ggml_get_op_params_i32(dst, 6);
        if (ggml_cuda_flash_attn_ext_sj_kvarn_compact_direct_sel_skip_rows_mask(ctx, dst) &&
                dst->src[8] && dst->src[8]->type == GGML_TYPE_I32) {
            resolve_ids = dst->src[8];
            mask_kind   = 2;
        } else {
            mask_kind = 1;
        }
    }
    // R6-M1: Derive exact ubatch token-row bitmask [tok0, tok0 + nr) for this stream's FA node!
    uint32_t tok0 = 0u;
    const uint32_t nr = uint32_t(std::max<int>(1, queries));
    if (ids && ids->view_src && ids->nb[1] > 0) {
        tok0 = uint32_t(ids->view_offs / ids->nb[1]);
    } else if (dst->src[0] && dst->src[0]->view_src && dst->src[0]->nb[1] > 0) {
        const auto * q_src = dst->src[0]->view_src;
        if (q_src->ne[3] > 1 && dst->src[0]->nb[3] > 0) {
            tok0 = uint32_t(dst->src[0]->view_offs / dst->src[0]->nb[3]) * nr;
        } else {
            tok0 = uint32_t(dst->src[0]->view_offs / dst->src[0]->nb[1]);
        }
    }
    uint32_t stream_row_mask = 0xFFFFFFFFu;
    if (tok0 < 32u) {
        const uint32_t span = std::min<uint32_t>(nr, 32u - tok0);
        stream_row_mask = (span >= 32u) ? 0xFFFFFFFFu : (((1u << span) - 1u) << tok0);
    } else {
        stream_row_mask = 0u;
    }
    const int32_t * dev_desc = static_cast<const int32_t *>(dst->src[6]->data);
    kv_tier_flush_paged_scores(ctx, e, dev_desc, stream_row_mask);
    // Wait for any previous layer's async staging / ahead copy using the shared stage buffer before resetting it.
    ggml_cuda_kv_tier_join(ctx, dst->src[5]);
    if (b) {
        std::lock_guard<std::mutex> slock(b->stage_mtx);
        if (b->ahead_layer == e->map.base.layer && b->ahead_owner_ctx == &ctx) {
            b->ahead_layer     = -1;
            b->ahead_owner_ctx = nullptr;
        }
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap));
    const bool has_reset = (e->map.base.stage_n > 0);
    if (has_reset) {
        kv_tier_stage_reset_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
    }
    kv_tier_begin_epoch_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
    if (use_kv_rows) {
        const bool has_mask = (mask != nullptr && mask->data != nullptr &&
                               (mask->type == GGML_TYPE_I32 || mask->type == GGML_TYPE_F16));
        const int mask_is_f16 = (has_mask && mask->type == GGML_TYPE_F16) ? 1 : 0;
        kv_tier_mark_qsa_kv_rows_kernel<<<1, 1024, 0, ctx.stream()>>>(
                e->device_map, dev_desc,
                static_cast<const int32_t *>(kv_rows->data), int(kv_rows->ne[0]), n_slices,
                (counts && counts->data && counts->type == GGML_TYPE_I32) ? static_cast<const int32_t *>(counts->data) : nullptr,
                has_mask ? static_cast<const char *>(mask->data) : nullptr,
                has_mask ? (mask->nb[1] / sizeof(uint32_t)) : 0,
                has_mask ? (mask->nb[3] / sizeof(uint32_t)) : 0,
                has_mask ? int(mask->ne[3]) : 1,
                mask_is_f16,
                has_mask ? mask->nb[1] : 0,
                has_mask ? mask->nb[3] : 0,
                queries);
    } else {
        kv_tier_mark_qsa_kernel<<<1, 1024, 0, ctx.stream()>>>(
                e->device_map, dev_desc,
                static_cast<const int32_t *>(resolve_ids->data), resolve_ids->nb[1],
                int(resolve_ids->ne[0]), queries,
                static_cast<const char *>(mask->data), mask->nb[1], mask_n, mask_kind);
    }
    kv_tier_assign_clock_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
    kv_tier_record_launch(ctx, cap, e, has_reset, /*has_assign=*/true);
    // Overlap staging copy on stage_stream with hot-slot copy on ctx.stream(), then JOIN before attention! (R2-B1)
    kv_tier_launch_staged_copy(ctx, b, e);
    kv_tier_launch_probation_save(ctx.stream(), e, /*from_stage=*/false);
    kv_tier_copy_assigned_kernel<<<dim3(128, e->map.base.heads), 128, 0, ctx.stream()>>>(e->device_map);
    ggml_cuda_kv_tier_join(ctx, dst->src[5]);
    kv_tier_launch_probation_save(ctx.stream(), e, /*from_stage=*/true);
    if (e->ahead_mirror_host != nullptr && cap == cudaStreamCaptureStatusNone) {
        e->mirror_valid = true;
    }
    CUDA_CHECK(cudaGetLastError());
}

// GGML_KV_TIER_MARK_CTA (default 1, clamped to [1, 64]): CTAs of the strip-list mark kernel
static int kv_tier_mark_ctas() {
    static const int n = [] {
        const char * v = getenv("GGML_KV_TIER_MARK_CTA");
        return v ? std::min(64, std::max(1, atoi(v))) : 1;
    }();
    return n;
}

void ggml_cuda_kv_tier_prepare_strip_multi(
        ggml_backend_cuda_context & ctx, const ggml_tensor * body,
        const int32_t * desc, const int32_t * lists, int n_lists, int list_stride) {
    auto * e = kv_tier_entry(body);
    auto * b = kv_tier_buf_from_tensor(body);
    if (!e || !e->use_device_map || !e->device_map || !desc || !lists || n_lists <= 0) {
        return; // Stage 1: immediate host no-op
    }
    kv_tier_flush_paged_scores(ctx, e, desc);
    ggml_cuda_kv_tier_join(ctx, body);
    if (b) {
        std::lock_guard<std::mutex> slock(b->stage_mtx);
        if (b->ahead_layer == e->map.base.layer && b->ahead_owner_ctx == &ctx) {
            b->ahead_layer     = -1;
            b->ahead_owner_ctx = nullptr;
        }
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap));
    const bool has_reset = (e->map.base.stage_n > 0);
    if (has_reset) {
        kv_tier_stage_reset_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
    }
    kv_tier_begin_epoch_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
    const int mark_ctas = kv_tier_mark_ctas();
    kv_tier_mark_strip_lists_kernel<<<mark_ctas, mark_ctas == 1 ? 1024 : 256, 0, ctx.stream()>>>(e->device_map, desc, lists,
        n_lists, list_stride);
    kv_tier_assign_clock_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
    kv_tier_record_launch(ctx, cap, e, has_reset, /*has_assign=*/true);
    if (e->strip_bypass_open) {
        kv_tier_record_bypass(ctx, cap, e, -1); // a 9..32-row node that does resolve its strips
        e->strip_bypass_open = false;
    }
    // Overlap staging copy on stage_stream with hot-slot copy on ctx.stream(), then JOIN before attention! (R2-B1)
    kv_tier_launch_staged_copy(ctx, b, e);
    kv_tier_launch_probation_save(ctx.stream(), e, /*from_stage=*/false);
    kv_tier_copy_assigned_kernel<<<dim3(128, e->map.base.heads), 128, 0, ctx.stream()>>>(e->device_map);
    ggml_cuda_kv_tier_join(ctx, body);
    kv_tier_launch_probation_save(ctx.stream(), e, /*from_stage=*/true);
    if (e->ahead_mirror_host != nullptr && cap == cudaStreamCaptureStatusNone) {
        e->mirror_valid = true;
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_kv_tier_prepare_strip(
        ggml_backend_cuda_context & ctx, const ggml_tensor * body,
        const int32_t * desc, const int32_t * list) {
    ggml_cuda_kv_tier_prepare_strip_multi(ctx, body, desc, list, 1, 0);
}

void ggml_cuda_kv_tier_prepare_page(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    if (!dst || !dst->src[5] || !dst->src[6]) {
        return;
    }
    auto * e = kv_tier_entry(dst->src[5]);
    auto * b = kv_tier_buf_from_tensor(dst->src[5]);
    if (!e || !e->use_device_map || !e->device_map || e->map.base.cells != GGML_LSA_PAGE_CELLS) {
        return; // Stage 1: immediate host no-op
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap));
    const auto * mask = dst->src[3];
    const int queries = int(dst->src[0]->ne[1]);
    // Prefill (> 8 rows) or missing/unsupported mask: skip CLOCK/stage thrash (kernel reads master directly)
    if (queries > 8 || !mask || (mask->type != GGML_TYPE_F16 && mask->type != GGML_TYPE_I32) || mask->ne[3] != 1) {
        if (queries > 8) {
            kv_tier_record_bypass(ctx, cap, e, 1);
        }
        ggml_cuda_kv_tier_join(ctx, dst->src[5]);
        if (b) {
            std::lock_guard<std::mutex> slock(b->stage_mtx);
            if (b->ahead_layer == e->map.base.layer && b->ahead_owner_ctx == &ctx) {
                b->ahead_layer     = -1;
                b->ahead_owner_ctx = nullptr;
            }
        }
        if (e->map.base.stage_n > 0) {
            kv_tier_stage_reset_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
            kv_tier_record_launch(ctx, cap, e, /*has_reset=*/true, /*has_assign=*/false);
        }
        return;
    }
    const int mask_kind   = (mask->type == GGML_TYPE_I32) ? 1 : 0;
    const int mask_n      = mask_kind == 1 ? ggml_get_op_params_i32(dst, 6) : int(mask->ne[0]);
    const int nrows       = int(std::min<int64_t>(mask->ne[1], dst->src[0]->ne[1]));
    const int nheads_mask = std::max<int>(1, int(mask->ne[2]));
    const int32_t * dev_desc = static_cast<const int32_t *>(dst->src[6]->data);

    kv_tier_flush_paged_scores(ctx, e, dev_desc);
    ggml_cuda_kv_tier_join(ctx, dst->src[5]);
    if (b) {
        std::lock_guard<std::mutex> slock(b->stage_mtx);
        if (b->ahead_layer == e->map.base.layer && b->ahead_owner_ctx == &ctx) {
            b->ahead_layer     = -1;
            b->ahead_owner_ctx = nullptr;
        }
    }
    const bool has_reset = (e->map.base.stage_n > 0);
    if (has_reset) {
        kv_tier_stage_reset_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
    }
    kv_tier_begin_epoch_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
    const uint32_t warps_per_blk = 4;
    const uint32_t n_blocks = std::max<uint32_t>(1u, (e->records + warps_per_blk - 1u) / warps_per_blk);
    kv_tier_mark_page_mask_kernel<<<n_blocks, warps_per_blk * WARP_SIZE, 0, ctx.stream()>>>(
            e->device_map, dev_desc,
            static_cast<const char *>(mask->data), mask->nb[1], mask->nb[2],
            nrows, nheads_mask, mask_n, mask_kind);
    kv_tier_assign_clock_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
    kv_tier_record_launch(ctx, cap, e, has_reset, /*has_assign=*/true);
    // Overlap staging copy on stage_stream with hot-slot copy on ctx.stream(), then JOIN before attention! (R2-B1)
    kv_tier_launch_staged_copy(ctx, b, e);
    kv_tier_launch_probation_save(ctx.stream(), e, /*from_stage=*/false);
    kv_tier_copy_assigned_kernel<<<dim3(128, e->map.base.heads), 128, 0, ctx.stream()>>>(e->device_map);
    ggml_cuda_kv_tier_join(ctx, dst->src[5]);
    kv_tier_launch_probation_save(ctx.stream(), e, /*from_stage=*/true);
    if (e->ahead_mirror_host != nullptr && cap == cudaStreamCaptureStatusNone) {
        e->mirror_valid = true;
    }
    CUDA_CHECK(cudaGetLastError());
}

// R4-H1 + R4-M5 + R4-B1 + R5-B2 + R5-H4: Generalized DMA / async-stream stage-ahead across ALL 3 codecs,
// requiring EVERY previously queued reset (armed OR unarmed) and assign_clock to have completed on GPU
// before touching ahead_applied_host or arming ahead_ctl_host[0]!
static void kv_tier_issue_ahead(ggml_backend_cuda_context & ctx, kv_tier_buffer * b, kv_tier_tensor * next) {
    if (!b || !next || !next->use_device_map || !next->mirror_valid || b->pf_ever_issued ||
        b->stage != GGML_KV_TIER_STAGE3_HYBRID || !b->stage_buf2 ||
        !b->stage_stream || !b->prep_ready_ev || !b->stage_done_ev ||
        !next->ahead_mirror_host || !next->ahead_applied_host || !next->ahead_ctl_host ||
        !next->host_cpu || next->map.base.stage_n == 0) {
        return;
    }
    std::lock_guard<std::mutex> slock(b->stage_mtx);
    if (b->stage_pending) {
        return;
    }
    // R5-B2: Wait until EVERY previously queued reset (armed OR unarmed!) AND assign_clock for `next`
    // has completed on GPU before reading ahead_mirror_host, writing ahead_applied_host, or arming!
    const int32_t  armed_now   = reinterpret_cast<const volatile int32_t *>(next->ahead_ctl_host)[0];
    const uint32_t reset_done  = uint32_t(reinterpret_cast<const volatile int32_t *>(next->ahead_ctl_host)[1]);
    const uint32_t assign_done = uint32_t(reinterpret_cast<const volatile int32_t *>(next->ahead_ctl_host)[2]);
    if (armed_now != 0 ||
        reset_done != next->reset_launched ||
        assign_done != next->assign_launched ||
        next->assign_launched == 0u) {
        return;
    }

    const uint32_t sn = next->map.base.stage_n;
    // R5-H4: Reserve staging headroom for emerging misses on working-set shifts (never monopolize 100% of stage_n)!
    const uint32_t max_ahead = (sn > 1u) ? std::max<uint32_t>(1u, (sn * 3u) / 4u) : sn;
    const int32_t mirror_n = reinterpret_cast<const volatile int32_t *>(next->ahead_mirror_host)[0];
    const uint32_t raw_n = std::min<uint32_t>(uint32_t(std::max<int32_t>(0, mirror_n)), max_ahead);
    if (raw_n == 0) {
        return;
    }
    int32_t * applied = next->ahead_applied_host;
    uint32_t k = 0;
    for (uint32_t i = 0; i < raw_n; ++i) {
        const int32_t u = reinterpret_cast<const volatile int32_t *>(next->ahead_mirror_host)[1 + i];
        if (u >= 0 && uint32_t(u) < next->total_units) {
            applied[1 + k++] = u;
        }
    }
    if (k == 0) {
        return;
    }
    std::sort(applied + 1, applied + 1 + k);
    k = uint32_t(std::unique(applied + 1, applied + 1 + k) - (applied + 1));
    applied[0] = int32_t(k);

    // R4-H1: Snapshot per-record generation on ctx.stream() strictly BEFORE forking stage_stream so any
    // subsequent seal/rewrite of layer `next` increments rec_gen[] and causes stage_reset to reject stale bytes!
    kv_tier_snapshot_gen_kernel<<<1, 256, 0, ctx.stream()>>>(next->device_map);

    CUDA_CHECK(cudaEventRecord(b->prep_ready_ev, ctx.stream()));
    CUDA_CHECK(cudaStreamWaitEvent(b->stage_stream, b->prep_ready_ev, 0));
    if (b->in_place_codec) {
        const size_t stride = next->map.base.stride;
        for (uint32_t j = 0; j < k; ) {
            uint32_t run = 1;
            while (j + run < k && applied[1 + j + run] == applied[1 + j] + int32_t(run)) {
                ++run;
            }
            kv_tier_memcpy_host_chunked_async(
                    b,
                    next->map.base.stage + size_t(j) * stride,
                    next->host_cpu + size_t(applied[1 + j]) * stride,
                    size_t(run) * stride, cudaMemcpyHostToDevice, b->stage_stream);
            j += run;
        }
    } else {
        // R4-M5: Repacked 16-cell strips & 4-cell QSA pages unpack asynchronously on stage_stream!
        kv_tier_copy_ahead_repacked_kernel<<<dim3(k, next->map.base.heads), 128, 0, b->stage_stream>>>(next->device_map);
        b->ahead_repacked_units += k;
    }
    CUDA_CHECK(cudaEventRecord(b->stage_done_ev, b->stage_stream));
    b->stage_pending   = true;
    b->stage_owner_ctx = &ctx;
    b->ahead_layer     = next->map.base.layer;
    b->ahead_owner_ctx = &ctx;
    reinterpret_cast<volatile int32_t *>(next->ahead_ctl_host)[0] = 1;
}

// Generalized stage-ahead called after EVERY SJ-KVaRN decode attention (128-cell pages, 16-cell strips, 4-cell QSA).
void ggml_cuda_kv_tier_page_ahead(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    if (!dst || !dst->src[5] || !dst->src[6] || !dst->src[0] || dst->src[0]->ne[1] > 8) {
        return;
    }
    auto * e = kv_tier_entry(dst->src[5]);
    auto * b = kv_tier_buf_from_tensor(dst->src[5]);
    if (!e || !b || !e->use_device_map || b->stage != GGML_KV_TIER_STAGE3_HYBRID || !b->stage_buf2) {
        return;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap));
    if (cap != cudaStreamCaptureStatusNone) {
        return; // Captured CUDA graphs drive stage-ahead via ggml_cuda_kv_tier_ahead_replay_cut()!
    }
    const size_t next_li = size_t(e->map.base.layer + 1);
    if (next_li >= b->tensors.size()) {
        return;
    }
    auto * next = b->tensors[next_li].get();
    if (!next || next->map.base.stage == e->map.base.stage) {
        return;
    }
    kv_tier_issue_ahead(ctx, b, next);
}

void ggml_cuda_kv_tier_graph_begin(ggml_backend_cuda_context & ctx) {
    if (g_kv_tier_active_buffers.load(std::memory_order_acquire) == 0u) {
        return;
    }
    // R6-B1: Discard any stale capturing counters from an aborted previous capture on this context.
    {
        std::lock_guard<std::mutex> clock(g_kv_tier_cap_mutex);
        g_kv_tier_capturing.erase(&ctx);
    }
    std::lock_guard<std::mutex> lock(g_kv_tier_buffers_mutex);
    for (auto * b : g_kv_tier_buffers) {
        if (!b || b->device != ctx.device) {
            continue;
        }
        // Join any unconsumed predictive prefetch from a prior aborted graph on this context
        {
            std::lock_guard<std::mutex> plock(b->pf_mtx);
            for (auto & t : b->tensors) {
                kv_tier_pf_join_locked(ctx.stream(), t.get(), &ctx);
            }
        }
        // R4-B1: ONLY touch buffers whose pending work belongs to THIS calling CUDA context!
        std::lock_guard<std::mutex> slock(b->stage_mtx);
        if (b->stage_pending && b->stage_owner_ctx == &ctx && b->stage_done_ev) {
            CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), b->stage_done_ev, 0));
            b->stage_pending   = false;
            b->stage_owner_ctx = nullptr;
        }
        if (b->ahead_layer >= 0 && b->ahead_owner_ctx == &ctx) {
            // Unconsumed ahead arm from a previous aborted graph: sync ctx.stream() once and disarm cleanly
            // so ahead state never leaks across unrelated graphs (e.g., K-shift / defrag).
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            if (size_t(b->ahead_layer) < b->tensors.size()) {
                auto * t = b->tensors[size_t(b->ahead_layer)].get();
                if (t && t->ahead_ctl_host) {
                    t->ahead_ctl_host[0] = 0;
                    t->ahead_ctl_host[1] = int32_t(t->reset_launched);
                    t->ahead_ctl_host[2] = int32_t(t->assign_launched);
                }
            }
            b->ahead_layer     = -1;
            b->ahead_owner_ctx = nullptr;
        }
        if (b->want_ctx == &ctx) {
            kv_tier_want_serve(ctx, b);
        }
    }
}

// R6-B1: Exact CUDA-graph capture/launch accounting across initial capture, chunked capture, recapture,
// whole/chunked replay, shared executables, and lsa_ahead_graphs()==false!
void ggml_cuda_kv_tier_capture_commit(ggml_backend_cuda_context & ctx, const void * graph_ptr, size_t chunk_idx) {
    if (g_kv_tier_active_buffers.load(std::memory_order_acquire) == 0u) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_kv_tier_cap_mutex);
    auto it = g_kv_tier_capturing.find(&ctx);
    std::vector<kv_tier_cap_entry> entries;
    if (it != g_kv_tier_capturing.end()) {
        entries = std::move(it->second);
        g_kv_tier_capturing.erase(it);
    }
    if (!graph_ptr) {
        return;
    }
    const kv_tier_graph_chunk_key key{ graph_ptr, chunk_idx };
    if (entries.empty()) {
        g_kv_tier_exec_counts.erase(key);
    } else {
        g_kv_tier_exec_counts[key] = { &ctx, std::move(entries) };
    }
}

void ggml_cuda_kv_tier_on_graph_launch(ggml_backend_cuda_context & ctx, const void * graph_ptr, size_t chunk_idx) {
    GGML_UNUSED(ctx);
    if (g_kv_tier_active_buffers.load(std::memory_order_acquire) == 0u || !graph_ptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_kv_tier_cap_mutex);
    auto it = g_kv_tier_exec_counts.find({ graph_ptr, chunk_idx });
    if (it == g_kv_tier_exec_counts.end()) {
        return;
    }
    for (const auto & ce : it->second.entries) {
        if (!ce.e) {
            continue;
        }
        ce.e->reset_launched  += ce.resets;
        ce.e->assign_launched += ce.assigns;
        if (ce.bypass != 0) {
            kv_tier_count_bypass(ce.e, ce.bypass);
        }
        if (ce.assigns > 0u && ce.e->ahead_mirror_host != nullptr) {
            ce.e->mirror_valid = true;
        }
    }
}

void ggml_cuda_kv_tier_on_graph_trim(const void * graph_ptr, size_t n_tail) {
    if (!graph_ptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_kv_tier_cap_mutex);
    for (auto it = g_kv_tier_exec_counts.begin(); it != g_kv_tier_exec_counts.end(); ) {
        if (it->first.graph_ptr == graph_ptr && it->first.chunk_idx > n_tail) {
            it = g_kv_tier_exec_counts.erase(it);
        } else {
            ++it;
        }
    }
}

void ggml_cuda_kv_tier_on_ctx_destroy(const ggml_backend_cuda_context * ctx) {
    if (!ctx) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(g_kv_tier_cap_mutex);
        g_kv_tier_capturing.erase(ctx);
        for (auto it = g_kv_tier_exec_counts.begin(); it != g_kv_tier_exec_counts.end(); ) {
            if (it->second.owner_ctx == ctx) {
                it = g_kv_tier_exec_counts.erase(it);
            } else {
                ++it;
            }
        }
    }
    {
        std::lock_guard<std::mutex> rlock(g_kv_tier_replay_mutex);
        g_kv_tier_replay_map.erase(ctx);
    }
    {
        std::lock_guard<std::mutex> lock(g_kv_tier_buffers_mutex);
        for (auto * b : g_kv_tier_buffers) {
            if (b && b->want_ctx == ctx) {
                b->want_ctx = nullptr;
            }
        }
    }
}

// R4-M5 + R5-M3: Chunked CUDA graph replay support for ALL 3 tiered codecs (128-cell pages, 16-cell strips, 4-cell QSA)!
// Allow cuts during Stage 2 capture too (ahead issuance itself defers until Stage 3 in kv_tier_issue_ahead) so
// in-place Stage 2 graph capture immediately enables zero-recapture Stage 3 chunked ahead replay!
static kv_tier_tensor * kv_tier_ahead_g_entry(const ggml_tensor * node, int dev, kv_tier_buffer ** out_buf) {
    if (!node || node->op != GGML_OP_FLASH_ATTN_EXT || !node->src[0] || !node->src[5] || !node->src[6] ||
        node->src[0]->ne[1] > 8) {
        return nullptr;
    }
    auto * e = kv_tier_entry(node->src[5]);
    auto * b = kv_tier_buf_from_tensor(node->src[5]);
    if (!e || !b || !e->use_device_map ||
        (b->stage != GGML_KV_TIER_STAGE2_CUTOVER && b->stage != GGML_KV_TIER_STAGE3_HYBRID) ||
        !b->stage_buf2 || e->map.base.stage_n == 0 || !e->ahead_mirror_host ||
        !e->ahead_applied_host || !e->ahead_ctl_host || (dev >= 0 && b->device != dev)) {
        return nullptr;
    }
    if (out_buf) {
        *out_buf = b;
    }
    return e;
}

bool ggml_cuda_kv_tier_ahead_cut_at(const ggml_cgraph * cgraph, int i) {
    if (g_kv_tier_active_buffers.load(std::memory_order_acquire) == 0u || !cgraph || i <= 0 || i >= cgraph->n_nodes) {
        return false;
    }
    return kv_tier_ahead_g_entry(cgraph->nodes[i], -1, nullptr) != nullptr;
}

void ggml_cuda_kv_tier_ahead_replay_cut(
        ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph,
        const int * cuts, int n_cuts, int c) {
    if (g_kv_tier_active_buffers.load(std::memory_order_acquire) == 0u) {
        return;
    }
    kv_tier_replay_node cur{};
    kv_tier_replay_node next{};
    bool have_cur  = false;
    bool have_next = false;
    {
        std::lock_guard<std::mutex> rlock(g_kv_tier_replay_mutex);
        auto & st = g_kv_tier_replay_map[&ctx];
        size_t t = 0;
        if (c < 0) {
            st.nodes.clear();
            st.ok = false;
            if (!cgraph || !cuts || n_cuts <= 0) {
                return;
            }
            bool twice = false;
            for (int i = 0; i < cgraph->n_nodes; ++i) {
                kv_tier_buffer * b = nullptr;
                kv_tier_tensor * e = kv_tier_ahead_g_entry(cgraph->nodes[i], ctx.device, &b);
                if (!e) {
                    continue;
                }
                for (const auto & seen : st.nodes) {
                    if (seen.e == e) {
                        twice = true;
                        break;
                    }
                }
                st.nodes.push_back({ i, b, e });
            }
            if (st.nodes.empty() || twice) {
                return;
            }
            st.ok = true;
            t = 0;
        } else {
            if (!st.ok || !cuts || c >= n_cuts) {
                return;
            }
            size_t j = 0;
            while (j < st.nodes.size() && st.nodes[j].index != cuts[c]) {
                ++j;
            }
            if (j == st.nodes.size()) {
                return;
            }
            cur      = st.nodes[j];
            have_cur = true;
            t        = j + 1;
        }
        if (t < st.nodes.size()) {
            const auto & cand = st.nodes[t];
            bool cut_before_next = false;
            for (int k = c + 1; k < n_cuts; ++k) {
                if (cuts[k] == cand.index) {
                    cut_before_next = true;
                    break;
                }
            }
            if (cut_before_next && (!have_cur || (cand.buf == cur.buf && cand.e->map.base.stage != cur.e->map.base.stage))) {
                next      = cand;
                have_next = true;
            }
        }
    }
    if (have_cur && cur.buf && cur.e) {
        // Join cur's ahead copy on ctx.stream() before cur's captured chunk launches!
        std::lock_guard<std::mutex> slock(cur.buf->stage_mtx);
        if (cur.buf->stage_pending && cur.buf->stage_owner_ctx == &ctx && cur.buf->stage_done_ev) {
            CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), cur.buf->stage_done_ev, 0));
            cur.buf->stage_pending   = false;
            cur.buf->stage_owner_ctx = nullptr;
        }
        if (cur.buf->ahead_layer == cur.e->map.base.layer && cur.buf->ahead_owner_ctx == &ctx) {
            cur.buf->ahead_layer     = -1;
            cur.buf->ahead_owner_ctx = nullptr;
        }
    }
    // Note (R6-B1): Launch counts are updated strictly in ggml_cuda_kv_tier_on_graph_launch() at every cudaGraphLaunch!
    if (have_next && next.buf && next.e) {
        kv_tier_issue_ahead(ctx, next.buf, next.e);
    }
}

void ggml_backend_cuda_kv_tier_bind_scores(
        const ggml_tensor * scores, const ggml_tensor * body,
        uint32_t score_unit_cells, uint32_t sink_cells, bool paged) {
    if (!scores || !body || score_unit_cells == 0) {
        return;
    }
    if (!ggml_cuda_kv_tier_is_tensor(body)) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_kv_tier_score_mutex);
    g_kv_tier_score_map[scores] = { body, score_unit_cells, sink_cells, paged, nullptr, nullptr, -1, 0u };
    g_kv_tier_score_sink_count.store((uint32_t) g_kv_tier_score_map.size(), std::memory_order_release);
}

void ggml_backend_cuda_kv_tier_bind_qsa_scores(
        const ggml_tensor * scores, const ggml_tensor * body,
        uint32_t score_unit_cells, uint32_t sink_cells, bool paged,
        const ggml_tensor * pool_idxs, const ggml_tensor * pool_idxs_node, int pool_idxs_src,
        uint32_t n_kv_sentinel) {
    if (!scores || !body || score_unit_cells == 0) {
        return;
    }
    if (!ggml_cuda_kv_tier_is_tensor(body)) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_kv_tier_score_mutex);
    g_kv_tier_score_map[scores] = {
        body, score_unit_cells, sink_cells, paged,
        pool_idxs, pool_idxs_node, pool_idxs_src, n_kv_sentinel
    };
    g_kv_tier_score_sink_count.store((uint32_t) g_kv_tier_score_map.size(), std::memory_order_release);
}

void ggml_backend_cuda_kv_tier_unbind_scores(const ggml_tensor * scores) {
    if (!scores) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_kv_tier_score_mutex);
    auto it = g_kv_tier_score_map.find(scores);
    if (it != g_kv_tier_score_map.end()) {
        if (auto * e = kv_tier_entry(it->second.body)) {
            e->has_logical_scores       = false;
            e->logical_scores_pool_mode = false;
        }
        g_kv_tier_score_map.erase(it);
        g_kv_tier_score_sink_count.store((uint32_t) g_kv_tier_score_map.size(), std::memory_order_release);
    }
}

bool ggml_cuda_kv_tier_has_score(const ggml_tensor * scores) {
    if (scores == nullptr || g_kv_tier_score_sink_count.load(std::memory_order_acquire) == 0u) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_kv_tier_score_mutex);
    return g_kv_tier_score_map.find(scores) != g_kv_tier_score_map.end();
}

void ggml_cuda_kv_tier_ingest_scores(ggml_backend_cuda_context & ctx, const ggml_tensor * scores) {
    // Zero-overhead fast path in Stage 1 or when LLAMA_KV_TIER is off (no mutex lock!)
    if (g_kv_tier_active_buffers.load(std::memory_order_acquire) == 0u ||
        g_kv_tier_score_sink_count.load(std::memory_order_acquire) == 0u ||
        !scores || scores->type != GGML_TYPE_F32) {
        return;
    }
    kv_tier_score_binding bind{};
    {
        std::lock_guard<std::mutex> lock(g_kv_tier_score_mutex);
        auto it = g_kv_tier_score_map.find(scores);
        if (it == g_kv_tier_score_map.end()) {
            return;
        }
        bind = it->second;
    }
    auto * e = kv_tier_entry(bind.body);
    if (!e || !e->use_device_map || !e->map.unit_imp || !scores->data) {
        return;
    }
    // Skip large prefill batches (decode / multi-user decode up to 32 rows for QSA, <= 8 for LSA).
    const int64_t max_rows = (bind.pool_idxs != nullptr || bind.pool_idxs_node != nullptr) ? 32 : 8;
    if (scores->ne[1] <= 0 || scores->ne[1] > max_rows) {
        e->has_logical_scores       = false;
        e->logical_scores_pool_mode = false;
        return;
    }
    const int64_t n_su       = scores->ne[0];
    const int64_t n_rows     = scores->ne[1];
    const int64_t row_stride = int64_t(scores->nb[1] / sizeof(float));

    // R6-M1: QSA pool-coordinate path (handles both single-user and multi-user concatenated pool layouts!).
    const ggml_tensor * pidx_t = bind.pool_idxs;
    if (bind.pool_idxs_node != nullptr && bind.pool_idxs_src >= 0 && bind.pool_idxs_src < GGML_MAX_SRC &&
        bind.pool_idxs_node->src[bind.pool_idxs_src] != nullptr) {
        pidx_t = bind.pool_idxs_node->src[bind.pool_idxs_src];
    }
    if (pidx_t != nullptr && pidx_t->data != nullptr && pidx_t->type == GGML_TYPE_I32 &&
        e->logical_unit_imp && e->logical_pool_cell && e->logical_pool_mask &&
        e->logical_pool_count && e->logical_pool_cap > 0u) {
        bool dev_accessible = (pidx_t->buffer != nullptr && !ggml_backend_buffer_is_host(pidx_t->buffer));
        if (!dev_accessible && pidx_t->buffer == nullptr) {
            cudaPointerAttributes attr{};
            if (cudaPointerGetAttributes(&attr, pidx_t->data) == cudaSuccess) {
                dev_accessible = (attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged);
            } else {
                (void) cudaGetLastError();
            }
        }
        if (dev_accessible) {
            const size_t pidx_row_bytes = (pidx_t->ne[1] >= n_su && pidx_t->nb[1] >= sizeof(int32_t))
                    ? pidx_t->nb[1]
                    : (size_t(std::max<uint32_t>(1u, bind.score_unit_cells)) * sizeof(int32_t));
            CUDA_CHECK(cudaMemsetAsync(e->logical_pool_count, 0, sizeof(uint32_t), ctx.stream()));
            const uint32_t p_blocks = std::max<uint32_t>(1u, uint32_t((n_su + 255) / 256));
            kv_tier_ingest_qsa_pool_scores_kernel<<<p_blocks, 256, 0, ctx.stream()>>>(
                    e->logical_unit_imp, e->logical_pool_cell, e->logical_pool_mask,
                    e->logical_pool_count, e->logical_pool_cap,
                    static_cast<const float *>(scores->data), n_su, n_rows, row_stride,
                    static_cast<const char *>(pidx_t->data), pidx_row_bytes,
                    bind.sink_cells, bind.n_kv_sentinel);
            CUDA_CHECK(cudaGetLastError());
            e->logical_score_unit_cells = bind.score_unit_cells;
            e->logical_scores_pool_mode = true;
            e->has_logical_scores       = true;
            return;
        }
    }

    const uint32_t n_blocks = std::max<uint32_t>(1u, (e->total_units + 255u) / 256u);
    if (bind.paged) {
        // R3-H4: Reduce scores->data IMMEDIATELY on ctx.stream() into persistent meta_pool storage
        // (e->logical_unit_imp) before GGML can recycle scores->data; scatter to physical records inside prepare_*!
        if (!e->logical_unit_imp) {
            return;
        }
        kv_tier_ingest_scores_kernel<<<n_blocks, 256, 0, ctx.stream()>>>(
                e->logical_unit_imp, e->total_units, e->map.base.cells, e->map.base.group,
                e->records, bind.sink_cells, nullptr,
                static_cast<const float *>(scores->data), n_su, n_rows, row_stride, bind.score_unit_cells);
        CUDA_CHECK(cudaGetLastError());
        e->logical_scores_pool_mode = false;
        e->has_logical_scores       = true;
        return;
    }
    kv_tier_ingest_scores_kernel<<<n_blocks, 256, 0, ctx.stream()>>>(
            e->map.unit_imp, e->total_units, e->map.base.cells, e->map.base.group,
            e->records, bind.sink_cells, nullptr,
            static_cast<const float *>(scores->data), n_su, n_rows, row_stride, bind.score_unit_cells);
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// Host 3-Stage Lifecycle Control
// ============================================================================

bool ggml_backend_cuda_kv_tier_get_stats(ggml_backend_buffer_t buf, ggml_kv_tier_stats * out) {
    if (!buf || !out || !ggml_cuda_kv_tier_is_buft(buf->buft)) {
        return false;
    }
    const auto * b = static_cast<const kv_tier_buffer *>(buf->context);
    *out = {};
    out->stage             = b->stage;
    out->parked            = b->parked;
    out->active_slots      = b->target_hot_units;
    out->stage_units       = b->stage_units;
    out->n_layers          = uint32_t(b->tensors.size());
    out->mapped_groups     = b->stage1_mapped_groups;
    out->vmm_reserved      = b->vmm_size;
    out->vmm_mapped        = b->vmm ? ggml_cuda_elastic_mapped(b->vmm) : 0;
    // R4-M6: Report total pinned host RAM including unified OS-page-aligned ahead mirror/applied/ctl buffer!
    out->pinned_host_bytes = b->host_bytes + b->ahead_host_bytes;
    out->meta_vram_bytes   = b->meta_pool_bytes + b->stage_buf_bytes + b->prob_buf_bytes;
    for (const auto & e : b->tensors) {
        if (e->meta_rec != nullptr) {
            out->meta_vram_bytes += ggml_kv_tier_meta_buf_bytes(b->type->spec.heads_local, b->type->spec.meta_head_bytes, e->meta_cap);
        }
    }
    out->evac_done_bytes   = b->evac_done_bytes;
    out->evac_total_bytes  = b->evac_total_bytes;
    out->graph_generation  = g_kv_tier_gen.load(std::memory_order_acquire);
    if (b->pf_stats_host != nullptr) {
        const uint64_t strip_bytes = uint64_t(b->type->spec.heads_local) * b->type->spec.unit_head_bytes;
        for (size_t li = 0; li < b->tensors.size(); ++li) {
            const volatile uint64_t * p = b->pf_stats_host + li * size_t(KV_TIER_PF_STAT_WORDS);
            out->pf_calls     += p[0];
            out->pf_assigned  += p[1];
            out->pf_hits      += p[2];
            out->own_resolves += p[3];
            out->promoted_hits  += p[7];
            out->stage_overflow += p[8];
            out->demand_misses  += ggml_kv_tier_demand_misses(p[5], p[6], p[8]);
            out->probation_hits       += p[9];
            out->probation_promotions += p[10];
            out->probation_inserts    += p[11];
            out->probation_evictions  += p[12];
            const uint64_t demand = ggml_kv_tier_demand_misses(p[5], p[6], p[8]);
            const uint64_t net    = ggml_kv_tier_net_pcie_bytes(demand, p[1] + p[17], p[13], strip_bytes);
            out->xlayer_pf_issued += p[14];
            out->xlayer_pf_hits   += p[15];
            out->xlayer_pf_waste  += p[16];
            out->net_pcie_bytes   += net;
            out->net_pcie_delta   += ggml_kv_tier_pcie_delta_bytes(net, demand, p[9], p[2], strip_bytes);
        }
    }
    if (b->stage != GGML_KV_TIER_STAGE1_FULL_VRAM && !b->tensors.empty()) {
        const auto & tm = b->tensors[0]->map;
        out->protect   = tm.base.protect;
        out->admit_win = ggml_kv_tier_admit_window(tm.base.protect, tm.admit_win);
    }
    out->probation_slots = b->prob_units;
    out->probation_bytes = b->prob_buf_bytes;
    out->use_device_map    = b->use_device_map;
    out->chunked_pin       = b->chunked_pin;
    return true;
}

bool ggml_backend_cuda_kv_tier_estimate_bytes(
        ggml_backend_buffer_t buf, uint32_t target_hot_units, uint32_t stage_units,
        uint32_t grow_to_groups, ggml_kv_tier_budget_est * out) {
    if (!buf || !out || !ggml_cuda_kv_tier_is_buft(buf->buft)) {
        return false;
    }
    const auto * b = static_cast<const kv_tier_buffer *>(buf->context);
    const auto & spec = b->type->spec;
    *out = {};
    if (b->tensors.empty()) {
        return true;
    }
    const uint32_t max_units = b->tensors[0]->total_units;
    const uint32_t eff_slots = std::max<uint32_t>(1u, std::min<uint32_t>(
            target_hot_units > 0 ? target_hot_units : max_units, max_units));
    const uint32_t eff_stage = spec.allow_stage ? stage_units : 0u;

    size_t meta_for_slots = 0;
    size_t meta_zero_slots = 0;
    size_t meta_rec_peak   = 0; // per-record metadata allocated during the plan (old + new coexist on growth)
    size_t growth_delta = 0;
    size_t hot_rounding = 0;
    size_t head_vmm_growth = 0;
    size_t host_total = 0;

    for (const auto & e : b->tensors) {
        out->total_units_all_layers += e->total_units;
        host_total += align_up(e->nbytes, 256);
        const uint32_t layer_slots = std::max<uint32_t>(1u, std::min(eff_slots, e->total_units));
        meta_for_slots  += kv_tier_meta_layout(e.get(), layer_slots, eff_stage, spec, nullptr);
        meta_zero_slots += kv_tier_meta_layout(e.get(), 0u, eff_stage, spec, nullptr);
        // Per-record metadata: the capacity kv_tier_meta_reserve will really allocate for the records needed (same
        // rounding), as new memory in the steady budget and, with old and new buffers coexisting during a growth, in
        // the transient peak; not one entry for every record the context could hold.
        {
            const bool in_s1 = (b->stage == GGML_KV_TIER_STAGE1_FULL_VRAM);
            const ggml_kv_tier_meta_plan mp = ggml_kv_tier_meta_plan_layer(spec.heads_local, spec.meta_head_bytes,
                    e->records, in_s1, e->meta_cap, b->stage1_mapped_groups,
                    std::max(grow_to_groups, b->stage1_mapped_groups));
            meta_zero_slots += mp.new_bytes;
            meta_rec_peak   += mp.peak_bytes;
        }

        // R4-M1: Exact per-layer 2 MiB VMM page delta using ACTUAL mapped prefix coverage (including enlarged hot arena head_pages)!
        if ((b->stage == GGML_KV_TIER_STAGE1_FULL_VRAM || (b->stage == GGML_KV_TIER_STAGE2_CUTOVER && !b->in_place_codec)) &&
            grow_to_groups > 0) {
            const uint32_t cur_g = std::min(b->stage1_mapped_groups, e->records);
            const uint32_t g = std::min(grow_to_groups, e->records);
            const size_t mapped_pfx = b->vmm ? ggml_cuda_elastic_mapped_prefix(b->vmm, e->vmm_off, e->nbytes) : size_t(e->head_pages);
            const size_t cur_pages = std::max<size_t>(
                    std::max<size_t>(e->head_pages, mapped_pfx),
                    align_up(size_t(cur_g) * spec.record_stride, b->vmm_page) / b->vmm_page);
            const size_t req_pages = align_up(size_t(g) * spec.record_stride, b->vmm_page) / b->vmm_page;
            if (req_pages > cur_pages) {
                growth_delta += (req_pages - cur_pages) * b->vmm_page;
            }
        }
        // R2-H2: Exact per-layer VMM 2 MiB rounding overhead AND any extra head VMM pages required if
        // planned hot slots exceed the currently mapped Stage 1 prefix!
        const size_t slot_raw   = size_t(layer_slots) * spec.heads_local * spec.unit_head_bytes;
        const size_t slot_vmm   = align_up(slot_raw, b->vmm_page);
        const size_t slot_pages = slot_vmm / b->vmm_page;
        hot_rounding += (slot_vmm - slot_raw);
        if (b->stage == GGML_KV_TIER_STAGE1_FULL_VRAM && slot_pages > e->head_pages) {
            head_vmm_growth += (slot_pages - e->head_pages) * b->vmm_page;
        }
    }

    const size_t stage_copies = b->tensors.size() > 1 ? 2u : 1u;
    const size_t stage_bytes = eff_stage > 0
            ? (size_t(eff_stage) * spec.heads_local * spec.unit_head_bytes * stage_copies)
            : 0u;

    // R4-M6: Include unified OS-page-aligned pinned ahead mirror/applied/ctl buffer in host RAM estimate!
    const size_t ahead_host_est = kv_tier_ahead_pinned_bytes(b->tensors.size(), eff_stage);

    out->vmm_growth_delta_bytes   = growth_delta;
    out->fixed_meta_bytes         = meta_zero_slots;
    out->per_slot_meta_bytes      = b->tensors.size() * (7u * sizeof(uint32_t)); // tags, stamp, ref, imp16, miss_page, miss_slot, pf_slot_epoch
    out->vmm_hot_rounding_bytes   = hot_rounding;
    out->cutover_peak_extra_bytes = meta_for_slots + meta_rec_peak + stage_bytes + head_vmm_growth;
    out->pinned_host_total_bytes  = host_total + ahead_host_est;
    return true;
}

bool ggml_backend_cuda_kv_tier_ensure_meta(ggml_backend_buffer_t buf, uint32_t need_records) {
    if (!buf || !ggml_cuda_kv_tier_is_buft(buf->buft)) {
        return false;
    }
    auto * b = static_cast<kv_tier_buffer *>(buf->context);
    if (b->stage == GGML_KV_TIER_STAGE1_FULL_VRAM) {
        return true; // Stage 1 keeps the metadata inside each record in VRAM
    }
    for (auto & e : b->tensors) {
        e->live_records = std::min(need_records, e->records);
    }
    return kv_tier_meta_reserve(b, need_records);
}

bool ggml_backend_cuda_kv_tier_set_hard_reserve(ggml_backend_buffer_t buf, size_t reserve_bytes) {
    if (!buf || !ggml_cuda_kv_tier_is_buft(buf->buft)) {
        return false;
    }
    auto * b = static_cast<kv_tier_buffer *>(buf->context);
    if (reserve_bytes > 0) {
        b->hard_reserve_bytes = reserve_bytes;
    }
    return true;
}

static bool kv_tier_check_hard_reserve_for_growth(const kv_tier_buffer * b, size_t delta_bytes) {
    if (delta_bytes == 0 || b->hard_reserve_bytes == 0) {
        return true;
    }
    ggml_cuda_set_device(b->device);
    size_t dfree = 0, dtotal = 0;
    if (ggml_cuda_mem_get_info_capped(&dfree, &dtotal) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    ggml_cuda_win_nvml_clamp_free(b->physical, &dfree);
    if (dfree < b->hard_reserve_bytes || (dfree - b->hard_reserve_bytes) < delta_bytes) {
        GGML_LOG_ERROR("%s: [KV-TIER] backend hard-cap guard rejected VMM growth (+%.1f MiB; free=%.1f MiB, reserve=%.1f MiB)\n",
                __func__, double(delta_bytes) / (1024.0 * 1024.0),
                double(dfree) / (1024.0 * 1024.0), double(b->hard_reserve_bytes) / (1024.0 * 1024.0));
        return false;
    }
    return true;
}

bool ggml_backend_cuda_kv_tier_extend_stage2_vmm(
        ggml_backend_buffer_t buf, uint32_t n_groups, ggml_backend_t owning_be) {
    if (!buf || !ggml_cuda_kv_tier_is_buft(buf->buft)) {
        return false;
    }
    auto * b = static_cast<kv_tier_buffer *>(buf->context);
    if (b->stage != GGML_KV_TIER_STAGE2_CUTOVER || b->in_place_codec || !b->vmm) {
        return false;
    }
    const uint32_t prev_g = b->stage1_mapped_groups;
    uint32_t target_g = prev_g;
    size_t delta_bytes = 0;
    const size_t stride = b->type->spec.record_stride;
    for (const auto & e : b->tensors) {
        const uint32_t g = std::min(n_groups, e->records);
        target_g = std::max(target_g, g);
        // R4-M1: Account for actual mapped prefix (including enlarged hot-arena head_pages)!
        const size_t mapped_pfx = ggml_cuda_elastic_mapped_prefix(b->vmm, e->vmm_off, e->nbytes);
        const size_t cur_p = std::max<size_t>(
                std::max<size_t>(e->head_pages, mapped_pfx),
                align_up(size_t(std::min(prev_g, e->records)) * stride, b->vmm_page) / b->vmm_page);
        const size_t req_p = align_up(size_t(g) * stride, b->vmm_page) / b->vmm_page;
        if (req_p > cur_p) {
            delta_bytes += (req_p - cur_p) * b->vmm_page;
        }
    }
    if (target_g <= prev_g) {
        return true;
    }
    // R3-H2: Enforce backend hard VRAM reserve before extending Stage 2 VMM!
    if (!kv_tier_check_hard_reserve_for_growth(b, delta_bytes)) {
        return false;
    }
    b->stage1_mapped_groups = target_g;
    if (!kv_tier_update_vmm_ranges(b, owning_be)) {
        b->stage1_mapped_groups = prev_g;
        return false;
    }
    // R7-H2: Mirror any authoritative host_valid[r] == 1 records inside [prev_g, target_g) H2D into
    // the newly zero-mapped VMM pages so Stage 2 GPU readers see authoritative bytes and subsequent
    // step_cutover expansion never overwrites host_cpu with zero-filled VMM pages!
    bool mirrored_any = false;
    for (auto & e : b->tensors) {
        const uint32_t g = std::min(target_g, e->records);
        if (e->host_cpu == nullptr || e->vmm_ptr == nullptr || e->host_valid.size() < g) {
            continue;
        }
        uint32_t r = std::min(prev_g, g);
        while (r < g) {
            if (e->host_valid[r] == 0) {
                ++r;
                continue;
            }
            uint32_t run_end = r + 1u;
            while (run_end < g && e->host_valid[run_end] != 0) {
                ++run_end;
            }
            kv_tier_memcpy_host_chunked_async(
                    b,
                    e->vmm_ptr  + size_t(r) * stride,
                    e->host_cpu + size_t(r) * stride,
                    size_t(run_end - r) * stride,
                    cudaMemcpyHostToDevice, b->copy_stream);
            mirrored_any = true;
            r = run_end;
        }
    }
    if (mirrored_any && b->copy_stream != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(b->copy_stream));
    }
    return true;
}

static bool kv_tier_map_groups_impl(
        ggml_backend_buffer_t buf, uint32_t n_groups, ggml_backend_t owning_be, bool enforce_reserve) {
    if (!buf || !ggml_cuda_kv_tier_is_buft(buf->buft)) {
        return false;
    }
    auto * b = static_cast<kv_tier_buffer *>(buf->context);
    if (b->stage != GGML_KV_TIER_STAGE1_FULL_VRAM || !b->vmm) {
        return false;
    }
    std::vector<size_t> off, len;
    off.reserve(b->tensors.size());
    len.reserve(b->tensors.size());
    const size_t stride = b->type->spec.record_stride;
    uint32_t mapped_g = 0;
    size_t delta_bytes = 0;
    for (auto & e : b->tensors) {
        const uint32_t g = n_groups == 0 ? e->records : std::min(n_groups, e->records);
        mapped_g = std::max(mapped_g, g);
        const size_t req_bytes = size_t(g) * stride;
        const size_t req_pages = align_up(req_bytes, b->vmm_page) / b->vmm_page;
        if (req_pages > e->head_pages) {
            delta_bytes += (req_pages - e->head_pages) * b->vmm_page;
        }
        if (req_bytes > 0) {
            off.push_back(e->vmm_off);
            len.push_back(req_bytes);
        }
    }
    // R3-H2: Enforce backend hard VRAM reserve on EVERY Stage 1 growth (set_tensor/memset_tensor
    // retries with enforce_reserve=false only on soft reserve dips before aborting on real OOM).
    if (enforce_reserve && !kv_tier_check_hard_reserve_for_growth(b, delta_bytes)) {
        return false;
    }
    const bool ok = (owning_be != nullptr)
            ? ggml_cuda_elastic_set_ranges(b->vmm, off.data(), len.data(), int(off.size()),
                    kv_tier_sync_backend_cb, owning_be)
            : ggml_cuda_elastic_set_ranges(b->vmm, off.data(), len.data(), int(off.size()));
    if (ok) {
        b->stage1_mapped_groups = mapped_g;
        for (auto & e : b->tensors) {
            const uint32_t g = n_groups == 0 ? e->records : std::min(n_groups, e->records);
            e->head_pages = uint32_t(align_up(size_t(g) * stride, b->vmm_page) / b->vmm_page);
        }
    }
    return ok;
}

bool ggml_backend_cuda_kv_tier_map_groups(
        ggml_backend_buffer_t buf, uint32_t n_groups, ggml_backend_t owning_be) {
    return kv_tier_map_groups_impl(buf, n_groups, owning_be, /*enforce_reserve=*/true);
}

static int kv_tier_test_fail_cutover() {
    const char * f = getenv("GGML_KV_TIER_TEST_FAIL_CUTOVER");
    return f ? atoi(f) : 0;
}

bool ggml_backend_cuda_kv_tier_begin_cutover(
        ggml_backend_buffer_t buf, const ggml_kv_tier_cutover_params * params) {
    if (!buf || !params || !ggml_cuda_kv_tier_is_buft(buf->buft)) {
        return false;
    }
    auto * b = static_cast<kv_tier_buffer *>(buf->context);
    const bool resume = b->parked; // a release_first cutover whose card allocations failed earlier
    if ((b->stage != GGML_KV_TIER_STAGE1_FULL_VRAM && !resume) || b->tensors.empty()) {
        return false;
    }

    const auto & spec = b->type->spec;
    ggml_cuda_set_device(b->device);
    bool released = resume;

    // H1: Snapshot Stage 1 head_pages up front so EVERY failure exit rolls back transactionally!
    std::vector<uint32_t> saved_head_pages(b->tensors.size(), 0u);
    for (size_t li = 0; li < b->tensors.size(); ++li) {
        saved_head_pages[li] = b->tensors[li]->head_pages;
    }
    const uint32_t max_units = b->tensors[0]->total_units;
    const uint32_t target_slots = std::max<uint32_t>(1u, std::min<uint32_t>(
            params->target_hot_units > 0 ? params->target_hot_units : max_units, max_units));
    const uint32_t stage_units = spec.allow_stage ? params->stage_units : 0u;

    // Host pointers and state of the records a release_first cutover has copied out.
    auto set_released_host = [&]() {
        for (size_t li = 0; li < b->tensors.size(); ++li) {
            auto & e = b->tensors[li];
            e->host_cpu    = b->host_cpu + e->host_off;
            e->host_dev    = b->host_dev + e->host_off;
            e->evac_target = b->released_recs[li];
            e->host_valid.assign(e->records, 0);
            std::fill_n(e->host_valid.begin(), b->released_recs[li], 1);
        }
    };
    auto rollback = [&]() -> bool {
        if (released) {
            // Map the released pages again and copy the records back. If another program holds the memory by now,
            // keep everything in host memory ("parked") and make the card allocations at a later call.
            kv_tier_free_stage23_resources(b, /*preserve_head_pages=*/true, /*keep_host=*/true);
            b->stage = GGML_KV_TIER_STAGE1_FULL_VRAM;
            bool back = !resume;
            if (back) {
                for (size_t li = 0; li < b->tensors.size(); ++li) {
                    b->tensors[li]->head_pages = saved_head_pages[li];
                }
                back = kv_tier_test_fail_cutover() != 2 && kv_tier_update_vmm_ranges(b, params->owning_be);
            }
            if (!back) {
                for (auto & e : b->tensors) {
                    const size_t slot_bytes = size_t(std::max<uint32_t>(1u, std::min(target_slots, e->total_units))) *
                            spec.heads_local * spec.unit_head_bytes;
                    e->head_pages = uint32_t(align_up(slot_bytes, b->vmm_page) / b->vmm_page);
                }
                set_released_host();
                b->stage         = GGML_KV_TIER_STAGE2_CUTOVER;
                b->parked        = true;
                b->parked_params = *params;
                return false;
            }
            for (size_t li = 0; li < b->tensors.size(); ++li) {
                auto & e = b->tensors[li];
                kv_tier_memcpy_host_chunked_sync(b, e->vmm_ptr, b->host_cpu + e->host_off,
                        size_t(b->released_recs[li]) * spec.record_stride, cudaMemcpyHostToDevice);
            }
        }
        kv_tier_free_stage23_resources(b, /*preserve_head_pages=*/true);
        b->stage = GGML_KV_TIER_STAGE1_FULL_VRAM;
        for (size_t li = 0; li < b->tensors.size(); ++li) {
            b->tensors[li]->head_pages = saved_head_pages[li];
        }
        return false;
    };

    b->target_hot_units = target_slots;
    b->stage_units      = stage_units;
    if (!resume) {
    // 1. Pack pinned host offsets (exact tensor bytes, no 2 MiB VMM padding waste).
    size_t host_total = 0;
    for (auto & e : b->tensors) {
        e->host_off = host_total;
        host_total += align_up(e->nbytes, 256);
    }
    if (!kv_tier_alloc_host_master(b, host_total)) {
        return rollback();
    }
    for (auto & e : b->tensors) {
        e->host_cpu = b->host_cpu + e->host_off;
        e->host_dev = b->host_dev + e->host_off;
    }

    // 2. release_first: copy every mapped record to the host master (needs no card memory), then unmap all but the
    // pages of the hot slots, so the allocations below fit on a full card.
    if (params->release_first) {
        kv_tier_sync_owner(b, params->owning_be);
        b->released_recs.assign(b->tensors.size(), 0u);
        for (size_t li = 0; li < b->tensors.size(); ++li) {
            auto & e = b->tensors[li];
            // not the page-rounded count: nothing above stage1_mapped_groups was written, and the metadata ends there
            const uint32_t cap = uint32_t(std::min<size_t>(std::min(e->records, b->stage1_mapped_groups),
                    (size_t(saved_head_pages[li]) * b->vmm_page) / spec.record_stride));
            b->released_recs[li] = cap;
            kv_tier_memcpy_host_chunked_sync(b, b->host_cpu + e->host_off, e->vmm_ptr,
                    size_t(cap) * spec.record_stride, cudaMemcpyDeviceToHost);
            const size_t slot_bytes = size_t(std::max<uint32_t>(1u, std::min(target_slots, e->total_units))) *
                    spec.heads_local * spec.unit_head_bytes;
            e->head_pages = std::min(saved_head_pages[li], uint32_t(align_up(slot_bytes, b->vmm_page) / b->vmm_page));
        }
        released = true;
        if (!kv_tier_update_vmm_ranges(b, params->owning_be)) {
            return rollback();
        }
    }
    }
    if (released) {
        set_released_host();
    }

    // 3. Single coalesced GPU metadata pool across all layers (includes persistent evac_rec_scratch & evac_dirty).
    size_t meta_total = 0;
    for (auto & e : b->tensors) {
        const uint32_t layer_slots = std::max<uint32_t>(1u, std::min(target_slots, e->total_units));
        meta_total += kv_tier_meta_layout(e.get(), layer_slots, stage_units, spec, nullptr);
    }
    if (cudaMalloc(&b->meta_pool, std::max<size_t>(meta_total, 256)) != cudaSuccess) {
        (void) cudaGetLastError();
        return rollback();
    }
    b->meta_pool_bytes = meta_total;
    CUDA_CHECK(cudaMemset(b->meta_pool, 0, meta_total));
    // Per-record metadata for the records written so far (the Stage 1 high-water) and the ones this batch needs, so no
    // kernel can index past it; if it cannot be allocated, the cutover is rolled back and Stage 1 is kept.
    if (!kv_tier_meta_reserve(b, std::max<uint32_t>(1u, std::max(b->stage1_mapped_groups, params->meta_records)))) {
        return rollback();
    }

    // TEST-ONLY (off unless set): GGML_KV_TIER_TEST_FAIL_CUTOVER=1 makes the card allocations of a cutover fail for
    // every codec; 2 also makes the rollback of a release_first cutover find no room to map the pages again (parked).
    if (kv_tier_test_fail_cutover() != 0) {
        return rollback();
    }

    // 4. Shared on-card staging buffer (shared sequentially across layers; optional double buffer).
    if (stage_units > 0) {
        const size_t one_stage = size_t(stage_units) * spec.heads_local * spec.unit_head_bytes;
        if (cudaMalloc(&b->stage_buf, one_stage) != cudaSuccess) {
            (void) cudaGetLastError();
            return rollback();
        }
        b->stage_buf_bytes = one_stage;
        if (b->tensors.size() > 1 && kv_tier_check_hard_reserve_for_growth(b, one_stage)) {
            if (cudaMalloc(&b->stage_buf2, one_stage) == cudaSuccess) {
                b->stage_buf_bytes += one_stage;
            } else {
                (void) cudaGetLastError();
                b->stage_buf2 = nullptr;
            }
        }
    }

    kv_tier_probation_alloc(b, params->probation_slots);

    // 5. Low-priority non-blocking D2H evacuation stream + event-ordered async staging stream (H7).
    int lo_prio = 0, hi_prio = 0;
    (void) cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio);
    if (cudaStreamCreateWithPriority(&b->copy_stream, cudaStreamNonBlocking, lo_prio) != cudaSuccess) {
        (void) cudaGetLastError();
        return rollback();
    }
    if (cudaStreamCreateWithPriority(&b->stage_stream, cudaStreamNonBlocking, hi_prio) != cudaSuccess ||
        cudaEventCreateWithFlags(&b->prep_ready_ev, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&b->stage_done_ev, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        return rollback();
    }
    if (cudaStreamCreateWithPriority(&b->pf_stream, cudaStreamNonBlocking, lo_prio) != cudaSuccess ||
        cudaEventCreateWithFlags(&b->pf_fork_ev, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        return rollback();
    }
    {
        const size_t pf_bytes = align_up(
                std::max<size_t>(b->tensors.size(), 1u) * size_t(KV_TIER_PF_STAT_WORDS) * sizeof(uint64_t), KV_TIER_OS_PAGE);
        void * pfh = nullptr;
        void * pfd = nullptr;
        if (cudaHostAlloc(&pfh, pf_bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
            pfh != nullptr &&
            cudaHostGetDevicePointer(&pfd, pfh, 0) == cudaSuccess &&
            pfd != nullptr) {
            std::memset(pfh, 0, pf_bytes);
            b->pf_stats_host       = static_cast<uint64_t *>(pfh);
            b->pf_stats_dev        = static_cast<uint64_t *>(pfd);
            b->pf_stats_host_bytes = pf_bytes;
        } else {
            (void) cudaGetLastError();
            if (pfh) {
                (void) cudaFreeHost(pfh);
            }
        }
    }

    // 5b. R4-M5 + R4-M6: Single OS-page-aligned mapped pinned host buffer for ALL layers' ahead staging
    // (supports 128-cell pages, 16-cell strips, and 4-cell QSA pages in eager AND CUDA graph replay!).
    const size_t layer_ahead_words = kv_tier_ahead_layer_words(stage_units);
    if (stage_units > 0 && b->stage_buf2 != nullptr && layer_ahead_words > 0) {
        const size_t ahead_bytes = kv_tier_ahead_pinned_bytes(b->tensors.size(), stage_units);
        void * ah_host = nullptr;
        void * ah_dev  = nullptr;
        if (cudaHostAlloc(&ah_host, ahead_bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
            ah_host != nullptr &&
            cudaHostGetDevicePointer(&ah_dev, ah_host, 0) == cudaSuccess &&
            ah_dev != nullptr) {
            std::memset(ah_host, 0, ahead_bytes);
            b->ahead_host_buf   = static_cast<int32_t *>(ah_host);
            b->ahead_host_dev   = static_cast<int32_t *>(ah_dev);
            b->ahead_host_bytes = ahead_bytes;
        } else {
            (void) cudaGetLastError();
            if (ah_host) {
                (void) cudaFreeHost(ah_host);
            }
        }
    }

    // 6. Initialize per-layer descriptors, head VMM page bounds, and Stage 2 evacuation queues.
    size_t meta_off = 0;
    size_t prob_off = 0;
    b->evac_done_bytes  = 0;
    b->evac_total_bytes = 0;
    const bool inplace = b->in_place_codec;

    for (size_t li = 0; li < b->tensors.size(); ++li) {
        auto & e = b->tensors[li];
        const uint32_t layer_slots = std::max<uint32_t>(1u, std::min(target_slots, e->total_units));
        const size_t   sz          = kv_tier_meta_layout(e.get(), layer_slots, stage_units, spec, b->meta_pool + meta_off);
        meta_off += sz;

        auto & tm = e->map;
        auto & m  = tm.base;
        m.protect        = std::max<uint32_t>(1u, params->protect);
        m.layer          = int32_t(li);
        m.stage          = (b->stage_buf2 && (li & 1u)) ? b->stage_buf2 : b->stage_buf;
        tm.stage         = GGML_KV_TIER_STAGE2_CUTOVER;
        // Never allow sink_units >= layer_slots (leaves at least 1 evictable slot, prevents CLOCK deadlock).
        tm.sink_units    = (layer_slots > 1u) ? std::min(params->sink_units, layer_slots - 1u) : 0u;
        tm.admit_2hit    = (params->admit_2hit && stage_units > 0u) ? 1u : 0u;
        tm.imp_lookahead = std::max<uint32_t>(1u, std::min<uint32_t>(params->imp_lookahead, 8u));
        tm.admit_win     = params->admit_win;
        if (b->prob_units > 0) {
            const size_t strip_bytes = size_t(spec.heads_local) * spec.unit_head_bytes;
            tm.prob = kv_tier_probation_layout(b->prob_buf + prob_off, b->prob_units, e->total_units, strip_bytes);
            prob_off += ggml_kv_tier_probation_layer_bytes(b->prob_units, e->total_units, strip_bytes);
        }
        if (b->ahead_host_buf != nullptr && b->ahead_host_dev != nullptr && layer_ahead_words > 0) {
            const size_t woff = li * layer_ahead_words;
            const size_t span = size_t(stage_units) + 1u;
            e->ahead_mirror_host  = b->ahead_host_buf + woff;
            e->ahead_applied_host = b->ahead_host_buf + woff + span;
            e->ahead_ctl_host     = b->ahead_host_buf + woff + 2u * span;
            e->reset_launched     = 0u;
            e->assign_launched    = 0u;
            tm.ahead_mirror_dev   = b->ahead_host_dev + woff;
            tm.ahead_applied_dev  = b->ahead_host_dev + woff + span;
            tm.ahead_ctl_dev      = b->ahead_host_dev + woff + 2u * span;
        }
        if (b->pf_stats_dev != nullptr) {
            tm.pf_stats_host = b->pf_stats_dev + li * size_t(KV_TIER_PF_STAT_WORDS);
        }
        if (cudaEventCreateWithFlags(&e->pf_done_ev, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            return rollback();
        }
        e->pf_pending   = false;
        e->pf_owner_ctx = nullptr;
        for (int s = 0; s < GGML_LSA_PREFETCH_SOURCES; ++s) {
            e->j3_issued[s] = false;
        }

        const size_t slot_vmm_bytes = size_t(layer_slots) * spec.heads_local * spec.unit_head_bytes;
        const uint32_t prev_mapped_pages = saved_head_pages[li];
        e->head_pages = uint32_t(align_up(slot_vmm_bytes, b->vmm_page) / b->vmm_page);

        const uint32_t mapped_rec_cap = uint32_t(std::min<size_t>(e->records,
                (size_t(prev_mapped_pages) * b->vmm_page) / spec.record_stride));
        // R4-H5: Respect exact n_sealed_records == 0 (e.g. fresh cache / direct restore into Stage 3)!
        const uint32_t n_sealed_req = std::min(params->n_sealed_records, e->records);
        const uint32_t n_sealed = std::min(n_sealed_req, mapped_rec_cap);
        e->evac_target = n_sealed;
        e->evac_cursor = 0;
        e->evac_order.clear();
        e->evac_order.reserve(n_sealed);
        e->vmm_table_live.assign(e->records, 0);
        e->in_evac_queue.assign(e->records, 0);

        std::vector<int32_t>  h_table(e->total_units, -1);
        std::vector<int32_t>  h_tags(layer_slots, -1);
        std::vector<uint32_t> h_stamp(layer_slots, 0u);
        std::vector<int32_t>  h_ref(layer_slots, 0);
        std::vector<uint32_t> h_imp16(layer_slots, 16384u);
        std::vector<uint32_t> h_evac(e->records, 1u);
        uint32_t filled = 0u;

        if (released) {
            // everything mapped is on the host already: nothing to evacuate
            e->evac_target = b->released_recs[li];
            e->host_valid.assign(e->records, 0);
            std::fill_n(e->host_valid.begin(), b->released_recs[li], 1);
            if (inplace) {
                for (uint32_t r = 0; r < std::min(b->released_recs[li], layer_slots); ++r) {
                    h_table[r] = int32_t(r);
                    h_tags[r]  = int32_t(r);
                    h_stamp[r] = 1u;
                    h_ref[r]   = 1;
                    filled++;
                }
            }
        } else if (inplace) {
            e->host_valid.assign(e->records, 1);
            // Prioritize tail records (r >= layer_slots, highest first) for D2H so tail VMM pages unmap ASAP.
            for (uint32_t r = n_sealed; r > layer_slots; --r) {
                const uint32_t rec = r - 1u;
                e->host_valid[rec]     = 0;
                e->vmm_table_live[rec] = 1; // B5: physical table entry still points to tail VMM!
                e->in_evac_queue[rec]  = 1;
                h_evac[rec]            = 0u;
                h_table[rec]           = int32_t(rec);
                e->evac_order.push_back(rec);
            }
            const uint32_t head_sealed = std::min(n_sealed, layer_slots);
            for (uint32_t r = 0; r < head_sealed; ++r) {
                e->host_valid[r]    = 0;
                e->in_evac_queue[r] = 1;
                h_evac[r]           = 0u;
                h_table[r]          = int32_t(r);
                h_tags[r]           = int32_t(r);
                h_stamp[r]          = 1u;
                h_ref[r]            = 1;
                e->evac_order.push_back(r);
                filled++;
            }
        } else {
            // Repacked shadow copy: mark ALL records host_valid = 0 until D2H completes so any record
            // sealed into VMM during Stage 2 is read from VMM by get_tensor, never uninitialized host RAM.
            e->host_valid.assign(e->records, 0);
            for (uint32_t r = 0; r < n_sealed; ++r) {
                h_evac[r]           = 0u;
                e->in_evac_queue[r] = 1;
                e->evac_order.push_back(r);
            }
        }

        b->evac_total_bytes += size_t(e->evac_order.size()) * spec.record_stride;

        CUDA_CHECK(cudaMemcpy(m.table,      h_table.data(), h_table.size() * sizeof(int32_t),  cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(m.tags,       h_tags.data(),  h_tags.size()  * sizeof(int32_t),  cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(m.stamp,      h_stamp.data(), h_stamp.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(m.ref,        h_ref.data(),   h_ref.size()   * sizeof(int32_t),  cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(tm.imp16,     h_imp16.data(), h_imp16.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(tm.evac_valid, h_evac.data(), h_evac.size()  * sizeof(uint32_t), cudaMemcpyHostToDevice));
        uint32_t h_ctl[KV_TIER_CTL_WORDS] = {};
        h_ctl[0] = 1u;
        h_ctl[3] = 1u;
        h_ctl[5] = filled;
        CUDA_CHECK(cudaMemcpy(m.ctl, h_ctl, sizeof(h_ctl), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(e->device_map, &tm, sizeof(tm), cudaMemcpyHostToDevice));
        e->use_device_map = inplace;
    }

    b->stage = GGML_KV_TIER_STAGE2_CUTOVER;
    // R5-M6: Use stream-scoped owning_be sync instead of nullptr (avoids cudaDeviceSynchronize() on cutover!).
    // released: the ranges are already the hot pages, and a repacked Stage 2 update would map the records again
    if (!released && !kv_tier_update_vmm_ranges(b, params->owning_be)) {
        return rollback();
    }
    b->parked = false;
    if (inplace) {
        b->use_device_map = true;
        b->type->active_tiered_buffers.fetch_add(1u, std::memory_order_acq_rel);
        g_kv_tier_active_buffers.fetch_add(1u, std::memory_order_acq_rel);
        // Single graph-generation bump at Stage 1 -> Stage 2 for in-place codecs (0 bumps at Stage 2 -> 3).
        g_kv_tier_gen.fetch_add(1ULL, std::memory_order_acq_rel);
    } else {
        // R4-M7: Repacked codecs bypass CUDA graphs during transient Stage 2 D2H drain so Stage 1 seal
        // graphs NEVER replay without evac_dirty tracking, and bump g_kv_tier_gen EXACTLY ONCE at Stage 2 -> 3!
        if (b->device >= 0 && b->device < GGML_CUDA_MAX_DEVICES) {
            g_kv_tier_repacked_s2_dev[b->device].fetch_add(1u, std::memory_order_acq_rel);
            b->repacked_s2_counted = true;
        }
    }
    return true;
}

// Helper: drain device evac_dirty flags for Stage 2 repacked codecs (B4), re-enqueuing resealed records.
static void kv_tier_drain_dirty_vmm(kv_tier_buffer * b, kv_tier_tensor * e) {
    if (b->in_place_codec || !e->map.evac_dirty || e->records == 0) {
        return;
    }
    const size_t stride = b->type->spec.record_stride;
    std::vector<uint32_t> dev_dirty(e->records, 0u);
    CUDA_CHECK(cudaMemcpy(dev_dirty.data(), e->map.evac_dirty, e->records * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    bool any_dirty = false;
    for (uint32_t r = 0; r < e->records; ++r) {
        if (dev_dirty[r] == 0u) {
            continue;
        }
        any_dirty = true;
        if (r < e->host_valid.size()) {
            e->host_valid[r] = 0;
        }
        if (r + 1u > e->evac_target) {
            e->evac_target = r + 1u;
        }
        if (r >= e->in_evac_queue.size()) {
            e->in_evac_queue.resize(e->records, 0);
        }
        if (e->in_evac_queue[r] == 0) {
            e->in_evac_queue[r] = 1;
            e->evac_order.push_back(r);
            b->evac_total_bytes += stride;
        }
    }
    if (any_dirty) {
        // R3-H3: Clear evac_dirty on explicitly ordered copy_stream and synchronize BEFORE returning
        // so a delayed default-stream memset can NEVER race/erase a subsequent nonblocking seal's dirty mark!
        cudaStream_t strm = b->copy_stream ? b->copy_stream : cudaStreamPerThread;
        CUDA_CHECK(cudaMemsetAsync(e->map.evac_dirty, 0, e->records * sizeof(uint32_t), strm));
        CUDA_CHECK(cudaStreamSynchronize(strm));
    }
}

bool ggml_backend_cuda_kv_tier_step_cutover(
        ggml_backend_buffer_t buf, size_t quantum_bytes, uint32_t n_sealed_records,
        bool urgent, ggml_backend_t owning_be) {
    if (!buf || !ggml_cuda_kv_tier_is_buft(buf->buft)) {
        return false;
    }
    auto * b = static_cast<kv_tier_buffer *>(buf->context);
    if (b->stage == GGML_KV_TIER_STAGE3_HYBRID) {
        return true;
    }
    if (b->stage != GGML_KV_TIER_STAGE2_CUTOVER) {
        return false;
    }
    if (b->parked) {
        ggml_kv_tier_cutover_params p = b->parked_params;
        p.owning_be = owning_be;
        if (!ggml_backend_cuda_kv_tier_begin_cutover(buf, &p)) {
            return false;
        }
    }

    const auto & spec   = b->type->spec;
    const size_t stride = spec.record_stride;
    // R9-M2 + R10-M1: Hard unconditional 256 MiB non-urgent backend budget ceiling (stride <= 256 MiB enforced at buft creation).
    constexpr size_t k_max_nonurgent_budget = size_t(256) << 20;
    GGML_ASSERT(stride <= k_max_nonurgent_budget);
    const size_t budget = urgent
            ? std::numeric_limits<size_t>::max()
            : std::min<size_t>(k_max_nonurgent_budget, std::max(stride, quantum_bytes));
    ggml_cuda_set_device(b->device);

    // Always order D2H evacuation after any in-flight compute-stream seal/attention work!
    kv_tier_sync_owner(b, owning_be);

    // B4: In repacked Stage 2, capture any newly sealed OR resealed VMM records before D2H!
    if (!b->in_place_codec) {
        for (auto & e : b->tensors) {
            kv_tier_drain_dirty_vmm(b, e.get());
            if (n_sealed_records > 0) {
                const uint32_t mapped_cap = std::min(e->records, std::max(e->evac_target, b->stage1_mapped_groups));
                const uint32_t want = std::min(n_sealed_records, mapped_cap);
                if (want > e->evac_target) {
                    for (uint32_t r = e->evac_target; r < want; ++r) {
                        // R7-H2: Preserve authoritative host writes landed via set_tensor/memset_tensor before extend!
                        // Any GPU seal onto record r sets evac_dirty[r] = 1, which kv_tier_drain_dirty_vmm already queued!
                        if (e->host_valid[r] != 0) {
                            continue;
                        }
                        if (e->in_evac_queue[r] == 0) {
                            e->in_evac_queue[r] = 1;
                            e->evac_order.push_back(r);
                            b->evac_total_bytes += stride;
                        }
                    }
                    e->evac_target = want;
                }
            }
        }
    }

    size_t copied_this_step = 0;
    bool   all_done         = true;
    struct completed_batch {
        kv_tier_tensor *      e;
        std::vector<uint32_t> recs;
    };
    std::vector<completed_batch> completed;

    for (auto & e : b->tensors) {
        // B5: For in-place Stage 2, read device evac_valid so any record resealed directly into host_dev
        // is recognized as host_valid=1, and collect any tail record that still has vmm_table_live==1 so
        // we clear m.table[r] = -1 on device BEFORE allowing its VMM page to be unmapped!
        std::vector<uint32_t> batch_recs;
        if (b->in_place_codec && e->map.evac_valid != nullptr) {
            std::vector<uint32_t> dev_evac(e->records, 0u);
            CUDA_CHECK(cudaMemcpy(dev_evac.data(), e->map.evac_valid, e->records * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            for (uint32_t r = 0; r < e->records; ++r) {
                if (dev_evac[r] != 0u) {
                    if (e->host_valid[r] == 0) {
                        e->host_valid[r] = 1;
                        b->evac_done_bytes += stride;
                    }
                    if (r >= e->map.base.slots && r < e->vmm_table_live.size() && e->vmm_table_live[r] != 0) {
                        batch_recs.push_back(r);
                    }
                }
            }
        }

        // H7 + R9-M2: Collect records to D2H strictly within `budget` (no straddling record overruns budget once
        // copied_this_step > 0), then coalesce contiguous runs into batched DMA!
        std::vector<uint32_t> to_copy;
        while (e->evac_cursor < e->evac_order.size()) {
            const uint32_t r = e->evac_order[e->evac_cursor];
            if (e->host_valid[r] != 0) {
                ++e->evac_cursor;
                if (r < e->in_evac_queue.size()) {
                    e->in_evac_queue[r] = 0;
                }
                if (b->in_place_codec && r >= e->map.base.slots &&
                    r < e->vmm_table_live.size() && e->vmm_table_live[r] != 0) {
                    batch_recs.push_back(r);
                }
                continue;
            }
            if (!urgent && copied_this_step > 0 && copied_this_step + stride > budget) {
                break;
            }
            ++e->evac_cursor;
            if (r < e->in_evac_queue.size()) {
                e->in_evac_queue[r] = 0;
            }
            to_copy.push_back(r);
            batch_recs.push_back(r);
            copied_this_step   += stride;
            b->evac_done_bytes += stride;
        }
        if (!to_copy.empty()) {
            std::sort(to_copy.begin(), to_copy.end());
            size_t idx = 0;
            while (idx < to_copy.size()) {
                const uint32_t run_start = to_copy[idx];
                uint32_t run_len = 1u;
                while (idx + run_len < to_copy.size() && to_copy[idx + run_len] == run_start + run_len) {
                    ++run_len;
                }
                kv_tier_memcpy_host_chunked_async(
                        b,
                        e->host_cpu + size_t(run_start) * stride,
                        e->vmm_ptr  + size_t(run_start) * stride,
                        size_t(run_len) * stride, cudaMemcpyDeviceToHost, b->copy_stream);
                idx += run_len;
            }
        }
        if (e->evac_cursor < e->evac_order.size()) {
            all_done = false;
        }
        if (!batch_recs.empty()) {
            std::sort(batch_recs.begin(), batch_recs.end());
            batch_recs.erase(std::unique(batch_recs.begin(), batch_recs.end()), batch_recs.end());
            completed.push_back({ e.get(), std::move(batch_recs) });
        }
    }

    if (copied_this_step > 0) {
        CUDA_CHECK(cudaStreamSynchronize(b->copy_stream));
    }

    bool tail_cleared = false;
    for (const auto & cb : completed) {
        auto * e = cb.e;
        for (uint32_t r : cb.recs) {
            e->host_valid[r] = 1;
            if (b->in_place_codec && r >= e->map.base.slots) {
                tail_cleared = true;
            }
        }
        if (b->in_place_codec && !cb.recs.empty()) {
            // B5: Clear device m.table[r] = -1 and sync BEFORE setting vmm_table_live[r] = 0!
            kv_tier_clear_tail_table_records(b, e, cb.recs);
        }
    }

    if (b->in_place_codec && tail_cleared) {
        kv_tier_update_vmm_ranges(b, owning_be);
    }

    if (!all_done) {
        return false;
    }

    // All sealed records are now safely mirrored in pinned host RAM -> commit Stage 3!
    if (!b->in_place_codec) {
        kv_tier_sync_owner(b, owning_be);
        // B4 + R9-M2 final check: copy any record dirtied between the last step and Stage 3 commit,
        // enforcing the same non-urgent budget ceiling (deferring commit to next step if budget is reached)!
        bool final_all_done = true;
        std::vector<std::pair<kv_tier_tensor *, uint32_t>> final_copied;
        for (auto & e : b->tensors) {
            kv_tier_drain_dirty_vmm(b, e.get());
            while (e->evac_cursor < e->evac_order.size()) {
                const uint32_t r = e->evac_order[e->evac_cursor];
                if (e->host_valid[r] != 0) {
                    ++e->evac_cursor;
                    e->in_evac_queue[r] = 0;
                    continue;
                }
                if (!urgent && copied_this_step > 0 && copied_this_step + stride > budget) {
                    final_all_done = false;
                    break;
                }
                ++e->evac_cursor;
                e->in_evac_queue[r] = 0;
                kv_tier_memcpy_host_chunked_async(
                        b,
                        e->host_cpu + size_t(r) * stride,
                        e->vmm_ptr  + size_t(r) * stride,
                        stride, cudaMemcpyDeviceToHost, b->copy_stream);
                final_copied.push_back({ e.get(), r });
                copied_this_step   += stride;
                b->evac_done_bytes += stride;
            }
        }
        if (!final_copied.empty()) {
            CUDA_CHECK(cudaStreamSynchronize(b->copy_stream));
            for (const auto & pr : final_copied) {
                pr.first->host_valid[pr.second] = 1;
            }
        }
        if (!final_all_done) {
            return false;
        }

        for (auto & e : b->tensors) {
            uint32_t meta_end = e->evac_target;
            // R2-H4: On Linux chunked_pin (mmap MAP_ANONYMOUS), untouched tail pages are already kernel-zeroed,
            // so when clear_val == 0 we skip the multi-GiB synchronous memset loop completely!
            const bool need_tail_fill = (!b->chunked_pin || b->clear_val != 0);
            for (uint32_t r = e->evac_target; r < e->records; ++r) {
                if (r >= e->host_valid.size() || e->host_valid[r] == 0) {
                    if (need_tail_fill) {
                        std::memset(e->host_cpu + size_t(r) * stride, b->clear_val, stride);
                    }
                } else {
                    meta_end = r + 1u;
                }
            }
            e->host_valid.assign(e->records, 1);
            if (spec.meta_head_bytes == GGML_QSA_META_HEAD_BYTES && meta_end > 0) {
                GGML_ASSERT(meta_end <= e->meta_cap);
                kv_tier_fill_meta_kernel<<<dim3(meta_end, spec.heads_local), 128, 0, b->copy_stream>>>(
                        e->device_map, 0, int(meta_end));
                CUDA_CHECK(cudaGetLastError());
            }
            std::vector<uint32_t> ones(e->records, 1u);
            CUDA_CHECK(cudaMemcpyAsync(e->map.evac_valid, ones.data(), ones.size() * sizeof(uint32_t),
                    cudaMemcpyHostToDevice, b->copy_stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(b->copy_stream));

        b->stage = GGML_KV_TIER_STAGE3_HYBRID;
        kv_tier_update_vmm_ranges(b, owning_be);

        for (auto & e : b->tensors) {
            e->map.stage      = GGML_KV_TIER_STAGE3_HYBRID;
            e->use_device_map = true;
            CUDA_CHECK(cudaMemcpy(e->device_map, &e->map, sizeof(e->map), cudaMemcpyHostToDevice));
        }
        b->use_device_map = true;
        kv_tier_want_alloc(b, spec);
        if (b->repacked_s2_counted) {
            b->repacked_s2_counted = false;
            if (b->device >= 0 && b->device < GGML_CUDA_MAX_DEVICES) {
                g_kv_tier_repacked_s2_dev[b->device].fetch_sub(1u, std::memory_order_acq_rel);
            }
        }
        b->type->active_tiered_buffers.fetch_add(1u, std::memory_order_acq_rel);
        g_kv_tier_active_buffers.fetch_add(1u, std::memory_order_acq_rel);
        // R4-M7: Single graph-generation bump for repacked codecs across Stage 1 -> 2 -> 3!
        g_kv_tier_gen.fetch_add(1ULL, std::memory_order_acq_rel);
    } else {
        // B5: Guarantee every tail table entry is cleared before unmapping tail pages in Stage 3!
        for (auto & e : b->tensors) {
            std::vector<uint32_t> rem;
            for (uint32_t r = e->map.base.slots; r < e->records; ++r) {
                if (r < e->vmm_table_live.size() && e->vmm_table_live[r] != 0) {
                    rem.push_back(r);
                }
            }
            if (!rem.empty()) {
                kv_tier_clear_tail_table_records(b, e.get(), rem);
            }
        }
        b->stage = GGML_KV_TIER_STAGE3_HYBRID;
        kv_tier_update_vmm_ranges(b, owning_be);
        for (auto & e : b->tensors) {
            e->map.stage = GGML_KV_TIER_STAGE3_HYBRID;
            CUDA_CHECK(cudaMemcpy(e->device_map, &e->map, sizeof(e->map), cudaMemcpyHostToDevice));
        }
    }
    return true;
}

bool ggml_backend_cuda_kv_tier_update_policy(
        ggml_backend_buffer_t buf, uint32_t protect, bool admit_2hit, uint32_t sink_units) {
    if (!buf || !ggml_cuda_kv_tier_is_buft(buf->buft)) {
        return false;
    }
    auto * b = static_cast<kv_tier_buffer *>(buf->context);
    if (b->stage == GGML_KV_TIER_STAGE1_FULL_VRAM) {
        return true;
    }
    ggml_cuda_set_device(b->device);
    const uint32_t p_clamped = std::max<uint32_t>(1u, protect);
    for (auto & e : b->tensors) {
        const uint32_t s_clamped = (e->map.base.slots > 1u)
                ? std::min(sink_units, e->map.base.slots - 1u) : 0u;
        const uint32_t a_val = (admit_2hit && b->stage_units > 0u) ? 1u : 0u;
        if (e->map.base.protect != p_clamped || e->map.admit_2hit != a_val || e->map.sink_units != s_clamped) {
            e->map.base.protect = p_clamped;
            e->map.admit_2hit   = a_val;
            e->map.sink_units   = s_clamped;
            if (e->device_map) {
                CUDA_CHECK(cudaMemcpy(e->device_map, &e->map, sizeof(e->map), cudaMemcpyHostToDevice));
            }
        }
    }
    return true;
}

bool ggml_backend_cuda_kv_tier_shrink_slots(
        ggml_backend_buffer_t buf, uint32_t new_hot_units, ggml_backend_t owning_be) {
    if (!buf || !ggml_cuda_kv_tier_is_buft(buf->buft)) {
        return false;
    }
    auto * b = static_cast<kv_tier_buffer *>(buf->context);
    if (b->stage != GGML_KV_TIER_STAGE3_HYBRID || new_hot_units == 0 || new_hot_units >= b->target_hot_units) {
        return true;
    }
    ggml_cuda_set_device(b->device);
    kv_tier_sync_owner(b, owning_be);
    if (b->stage_stream != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(b->stage_stream));
    }
    if (b->pf_stream != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(b->pf_stream));
    }
    {
        std::lock_guard<std::mutex> slock(b->stage_mtx);
        b->stage_pending   = false;
        b->stage_owner_ctx = nullptr;
        b->ahead_layer     = -1;
        b->ahead_owner_ctx = nullptr;
    }
    {
        std::lock_guard<std::mutex> plock(b->pf_mtx);
        for (auto & t : b->tensors) {
            t->pf_pending   = false;
            t->pf_owner_ctx = nullptr;
            for (int s = 0; s < GGML_LSA_PREFETCH_SOURCES; ++s) {
                t->j3_issued[s] = false;
            }
        }
    }
    const auto & spec = b->type->spec;
    for (auto & e : b->tensors) {
        e->mirror_valid = false;
        if (e->ahead_ctl_host != nullptr) {
            e->ahead_ctl_host[0] = 0;
            e->ahead_ctl_host[1] = int32_t(e->reset_launched);
            e->ahead_ctl_host[2] = int32_t(e->assign_launched);
        }
        const uint32_t old_slots = e->map.base.slots;
        const uint32_t new_slots = std::max<uint32_t>(1u, std::min(new_hot_units, old_slots));
        if (new_slots >= old_slots) {
            continue;
        }
        const uint32_t n_evict = old_slots - new_slots;
        const uint32_t nblk = std::max<uint32_t>(1u, (n_evict + 255u) / 256u);
        kv_tier_shrink_slots_kernel<<<nblk, 256, 0, b->copy_stream>>>(e->device_map, new_slots, old_slots);
        kv_tier_recount_occupied_kernel<<<1, 256, 0, b->copy_stream>>>(e->device_map, new_slots);
        CUDA_CHECK(cudaGetLastError());
        e->map.base.slots = new_slots;
        if (e->map.sink_units >= new_slots) {
            e->map.sink_units = (new_slots > 1u) ? (new_slots - 1u) : 0u;
        }
        CUDA_CHECK(cudaMemcpyAsync(e->device_map, &e->map, sizeof(e->map), cudaMemcpyHostToDevice, b->copy_stream));
        const size_t slot_vmm_bytes = size_t(new_slots) * spec.heads_local * spec.unit_head_bytes;
        e->head_pages = uint32_t(align_up(slot_vmm_bytes, b->vmm_page) / b->vmm_page);
    }
    CUDA_CHECK(cudaStreamSynchronize(b->copy_stream));
    b->target_hot_units = new_hot_units;
    return kv_tier_update_vmm_ranges(b, owning_be);
}

bool ggml_backend_cuda_kv_tier_reset_to_stage1(
        ggml_backend_buffer_t buf, uint32_t initial_groups, ggml_backend_t owning_be) {
    if (!buf || !ggml_cuda_kv_tier_is_buft(buf->buft)) {
        return false;
    }
    auto * b = static_cast<kv_tier_buffer *>(buf->context);
    kv_tier_sync_owner(b, owning_be);
    kv_tier_free_stage23_resources(b, /*preserve_head_pages=*/true);
    b->stage = GGML_KV_TIER_STAGE1_FULL_VRAM;
    if (ggml_backend_cuda_kv_tier_map_groups(buf, initial_groups, owning_be)) {
        return true;
    }
    // R2-H6: If restoring Stage 1 boot mapping fails, reconcile every tensor's head_pages and
    // stage1_mapped_groups to the exact surviving mapped VMM prefix so bookkeeping never lies!
    const size_t stride = b->type->spec.record_stride;
    uint32_t surviving_min = UINT32_MAX;
    for (auto & e : b->tensors) {
        const size_t pfx = b->vmm ? ggml_cuda_elastic_mapped_prefix(b->vmm, e->vmm_off, e->nbytes) : 0;
        e->head_pages = uint32_t(pfx);
        const uint32_t recs = uint32_t(std::min<size_t>(e->records, (pfx * b->vmm_page) / stride));
        surviving_min = std::min(surviving_min, recs);
    }
    b->stage1_mapped_groups = (surviving_min == UINT32_MAX) ? 0u : surviving_min;
    return false;
}

// Helper: extract one unit directly from pinned host_cpu in canonical on-card format (used by test_resolve on fallback).
static void kv_tier_extract_unit_host(
        const kv_tier_buffer * b, const kv_tier_tensor * e, int unit, char * dst) {
    const auto & spec = b->type->spec;
    const uint32_t units_per_rec = e->units_per_rec;
    const int record = unit / int(units_per_rec);
    const int sub    = unit % int(units_per_rec);
    const size_t head_rec_bytes = spec.record_stride / spec.heads_local;
    for (uint32_t head = 0; head < spec.heads_local; ++head) {
        const char * src = e->host_cpu + size_t(record) * spec.record_stride + size_t(head) * head_rec_bytes;
        if (spec.unit_cells == GGML_QSA_PAGE_CELLS && spec.meta_head_bytes == GGML_QSA_META_HEAD_BYTES) {
            const int first = sub * 4;
            char * d = dst + size_t(head) * GGML_QSA_PAGE_HEAD_BYTES;
            for (int i = 0; i < 1024; ++i) {
                const bool is_v  = i >= 512;
                const int  j     = i % 512;
                const int  token = first + j / 128;
                const int  dim   = 2 * (j % 128);
                const uint32_t b0 = ggml_sj_kvarn::code_bit(token, dim,     is_v, 256, 128, 4);
                const uint32_t b1 = ggml_sj_kvarn::code_bit(token, dim + 1, is_v, 256, 128, 4);
                const auto * payload = reinterpret_cast<const uint32_t *>(src + (is_v ? 16384 : 0));
                d[i] = char(((payload[b0 / 32] >> (b0 % 32)) & 15) |
                           (((payload[b1 / 32] >> (b1 % 32)) & 15) << 4));
            }
            for (int i = 0; i < 12; ++i) {
                const int off = i < 4 ? 33792 : i < 8 ? 34560 : 34816;
                reinterpret_cast<uint16_t *>(d + 1024)[i] =
                    reinterpret_cast<const uint16_t *>(src + off)[first + i % 4];
            }
        } else if (spec.unit_cells == GGML_LSA_STRIP_CELLS && spec.meta_head_bytes == GGML_QSA_META_HEAD_BYTES) {
            constexpr int D = 256, G = 128, STRIP = 2048;
            constexpr int v_payload = D * 4 / 8 * G;
            constexpr int k_tok     = v_payload + D * 4 / 8 * G + 4 * D;
            constexpr int v_scale   = k_tok + 2 * G + 2 * D;
            constexpr int v_zero    = v_scale + 2 * G;
            char * d = dst + size_t(head) * GGML_LSA_STRIP_HEAD_BYTES;
            std::memcpy(d,               src + sub * STRIP,             STRIP);
            std::memcpy(d + STRIP,       src + v_payload + sub * STRIP, STRIP);
            std::memcpy(d + 2 * STRIP,   src + k_tok   + sub * 32,      32);
            std::memcpy(d + 2 * STRIP + 32, src + v_scale + sub * 32,   32);
            std::memcpy(d + 2 * STRIP + 64, src + v_zero  + sub * 32,   32);
        } else if (spec.unit_cells == spec.record_cells) {
            std::memcpy(dst + size_t(head) * head_rec_bytes, src, head_rec_bytes);
        } else {
            const size_t ub = spec.unit_head_bytes;
            std::memcpy(dst + size_t(head) * ub, src + size_t(sub) * ub, ub);
        }
    }
}

bool ggml_backend_cuda_kv_tier_test_resolve(
        ggml_backend_buffer_t buf, const ggml_tensor * tensor,
        const int32_t * unit_ids_host, const float * unit_scores_host, uint32_t n_units,
        int32_t * out_table_entries, void * out_unit_bytes, size_t out_unit_stride) {
    if (!buf || !tensor || !unit_ids_host || n_units == 0 || !ggml_cuda_kv_tier_is_buft(buf->buft)) {
        return false;
    }
    auto * b = static_cast<kv_tier_buffer *>(buf->context);
    auto * e = kv_tier_entry(tensor);
    if (!e || !e->use_device_map || !e->device_map) {
        return false;
    }
    ggml_cuda_set_device(b->device);
    int32_t * d_ids    = nullptr;
    float   * d_scores = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ids, n_units * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_ids, unit_ids_host, n_units * sizeof(int32_t), cudaMemcpyHostToDevice));
    if (unit_scores_host != nullptr) {
        CUDA_CHECK(cudaMalloc(&d_scores, n_units * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_scores, unit_scores_host, n_units * sizeof(float), cudaMemcpyHostToDevice));
    }

    if (e->map.base.stage_n > 0) {
        kv_tier_stage_reset_kernel<<<1, 256>>>(e->device_map);
        ++e->reset_launched;
    }
    kv_tier_begin_epoch_kernel<<<1, 256>>>(e->device_map);
    const uint32_t nb = std::max<uint32_t>(1u, (n_units + 255u) / 256u);
    kv_tier_mark_units_body_kernel<<<nb, 256>>>(e->device_map, d_ids, d_scores, n_units);
    kv_tier_assign_clock_kernel<<<1, 256>>>(e->device_map);
    ++e->assign_launched;
    kv_tier_launch_probation_save(0, e, /*from_stage=*/false);
    kv_tier_copy_assigned_kernel<<<dim3(64, e->map.base.heads), 128>>>(e->device_map);
    if (e->map.base.stage_n > 0) {
        kv_tier_copy_staged_kernel<<<dim3(64, e->map.base.heads), 128>>>(e->device_map);
    }
    kv_tier_launch_probation_save(0, e, /*from_stage=*/true);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> h_table(e->total_units);
    CUDA_CHECK(cudaMemcpy(h_table.data(), e->map.base.table, e->total_units * sizeof(int32_t), cudaMemcpyDeviceToHost));
    const size_t unit_total_bytes = size_t(e->map.base.heads) * e->map.unit_head_bytes;

    for (uint32_t i = 0; i < n_units; ++i) {
        const int32_t u = unit_ids_host[i];
        const int32_t entry = (u >= 0 && uint32_t(u) < e->total_units) ? h_table[u] : -1;
        if (out_table_entries) {
            out_table_entries[i] = entry;
        }
        if (out_unit_bytes && out_unit_stride >= unit_total_bytes) {
            char * dst = static_cast<char *>(out_unit_bytes) + size_t(i) * out_unit_stride;
            if (entry >= 0) {
                const size_t off = (e->map.base.cells == e->map.base.group)
                        ? size_t(entry) * e->map.base.stride
                        : size_t(entry) * unit_total_bytes;
                CUDA_CHECK(cudaMemcpy(dst, e->map.base.card + off, unit_total_bytes, cudaMemcpyDeviceToHost));
            } else if (entry <= -3 && e->map.base.stage != nullptr) {
                const uint32_t k = uint32_t(-3 - entry);
                const size_t off = (e->map.base.cells == e->map.base.group)
                        ? size_t(k) * e->map.base.stride
                        : size_t(k) * unit_total_bytes;
                CUDA_CHECK(cudaMemcpy(dst, e->map.base.stage + off, unit_total_bytes, cudaMemcpyDeviceToHost));
            } else if (u >= 0 && uint32_t(u) < e->total_units && e->host_cpu != nullptr) {
                // M4: Return real decoded host-master bytes on fallback (never zero-fill!).
                kv_tier_extract_unit_host(b, e, u, dst);
            } else {
                std::memset(dst, 0, unit_total_bytes);
            }
        }
    }

    CUDA_CHECK(cudaFree(d_ids));
    if (d_scores) {
        CUDA_CHECK(cudaFree(d_scores));
    }
    return true;
}

bool ggml_backend_cuda_kv_tier_test_capture_replay(
        ggml_backend_buffer_t buf, const ggml_tensor * tensor,
        const int32_t * unit_ids_host, uint32_t n_units,
        uint32_t new_protect, bool new_admit_2hit, uint32_t new_sink_units,
        int32_t * out_table_before, int32_t * out_table_after) {
    if (!buf || !tensor || !unit_ids_host || n_units == 0 || !ggml_cuda_kv_tier_is_buft(buf->buft)) {
        return false;
    }
    auto * b = static_cast<kv_tier_buffer *>(buf->context);
    auto * e = kv_tier_entry(tensor);
    if (!e || !e->use_device_map || !e->device_map) {
        return false;
    }
    ggml_cuda_set_device(b->device);

    int32_t * d_ids = nullptr;
    cudaStream_t cap_stream = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ids, n_units * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_ids, unit_ids_host, n_units * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking));

    // Capture a REAL CUDA graph of the entire resolve pipeline!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeRelaxed));
    if (e->map.base.stage_n > 0) {
        kv_tier_stage_reset_kernel<<<1, 256, 0, cap_stream>>>(e->device_map);
    }
    kv_tier_begin_epoch_kernel<<<1, 256, 0, cap_stream>>>(e->device_map);
    const uint32_t nb = std::max<uint32_t>(1u, (n_units + 255u) / 256u);
    kv_tier_mark_units_body_kernel<<<nb, 256, 0, cap_stream>>>(e->device_map, d_ids, nullptr, n_units);
    kv_tier_assign_clock_kernel<<<1, 256, 0, cap_stream>>>(e->device_map);
    kv_tier_launch_probation_save(cap_stream, e, /*from_stage=*/false);
    kv_tier_copy_assigned_kernel<<<dim3(64, e->map.base.heads), 128, 0, cap_stream>>>(e->device_map);
    if (e->map.base.stage_n > 0) {
        kv_tier_copy_staged_kernel<<<dim3(64, e->map.base.heads), 128, 0, cap_stream>>>(e->device_map);
    }
    kv_tier_launch_probation_save(cap_stream, e, /*from_stage=*/true);
    CUDA_CHECK(cudaStreamEndCapture(cap_stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    // Launch #1 (with original policy)
    if (e->map.base.stage_n > 0) { ++e->reset_launched; }
    ++e->assign_launched;
    CUDA_CHECK(cudaGraphLaunch(exec, cap_stream));
    CUDA_CHECK(cudaStreamSynchronize(cap_stream));
    std::vector<int32_t> h_table(e->total_units);
    if (out_table_before) {
        CUDA_CHECK(cudaMemcpy(h_table.data(), e->map.base.table, e->total_units * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < n_units; ++i) {
            const int32_t u = unit_ids_host[i];
            out_table_before[i] = (u >= 0 && uint32_t(u) < e->total_units) ? h_table[u] : -1;
        }
    }

    // Mutate policy LIVE WITHOUT re-capturing the CUDA graph (H3 verification)!
    if (!ggml_backend_cuda_kv_tier_update_policy(buf, new_protect, new_admit_2hit, new_sink_units)) {
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
        CUDA_CHECK(cudaStreamDestroy(cap_stream));
        CUDA_CHECK(cudaFree(d_ids));
        return false;
    }

    // Launch #2 (replaying the EXACT SAME cudaGraphExec_t!)
    if (e->map.base.stage_n > 0) { ++e->reset_launched; }
    ++e->assign_launched;
    CUDA_CHECK(cudaGraphLaunch(exec, cap_stream));
    CUDA_CHECK(cudaStreamSynchronize(cap_stream));
    if (out_table_after) {
        CUDA_CHECK(cudaMemcpy(h_table.data(), e->map.base.table, e->total_units * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < n_units; ++i) {
            const int32_t u = unit_ids_host[i];
            out_table_after[i] = (u >= 0 && uint32_t(u) < e->total_units) ? h_table[u] : -1;
        }
    }

    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(cap_stream));
    CUDA_CHECK(cudaFree(d_ids));
    return true;
}

bool ggml_backend_cuda_kv_tier_test_seal_refresh(
        ggml_backend_buffer_t buf, const ggml_tensor * tensor,
        uint32_t record_id, const void * record_bytes) {
    if (!buf || !tensor || !record_bytes || !ggml_cuda_kv_tier_is_buft(buf->buft)) {
        return false;
    }
    auto * b = static_cast<kv_tier_buffer *>(buf->context);
    auto * e = kv_tier_entry(tensor);
    if (!e || record_id >= e->records) {
        return false;
    }
    ggml_cuda_set_device(b->device);
    const size_t stride = b->type->spec.record_stride;
    uint8_t * seal_dst = ggml_cuda_kv_tier_seal_output(tensor);
    if (!seal_dst) {
        return false;
    }
    // Write sealed record bytes to exact ggml_cuda_kv_tier_seal_output() destination
    CUDA_CHECK(cudaMemcpy(seal_dst + size_t(record_id) * stride, record_bytes, stride, cudaMemcpyHostToDevice));
    // Invoke exact refresh / dirty-mark kernel path matching ggml_cuda_kv_tier_refresh()!
    if (b->stage == GGML_KV_TIER_STAGE2_CUTOVER && !e->use_device_map && e->device_map && e->map.evac_dirty) {
        kv_tier_mark_dirty_vmm_kernel<<<1, 32>>>(e->device_map, nullptr, int(record_id), int(record_id + 1u));
        CUDA_CHECK(cudaGetLastError());
    } else if (e->use_device_map && e->device_map) {
        kv_tier_refresh_kernel<<<dim3(1u, e->map.base.heads), 128>>>(
                e->device_map, nullptr, int(record_id), int(record_id + 1u));
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    return true;
}

// Consumer kernel simulating an immediate attention read on the compute stream right after async stage join (R2-B1).
static __global__ void kv_tier_test_consume_units_kernel(
        const ggml_cuda_tiered_map * d_tm, const int32_t * unit_ids, uint32_t n_units,
        char * out_buf, size_t out_stride) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const auto & m = tm.base;
    const uint32_t i = blockIdx.x;
    if (i >= n_units) {
        return;
    }
    const int32_t u = unit_ids[i];
    const uint32_t total_units = m.records * (m.group / m.cells);
    if (u < 0 || uint32_t(u) >= total_units) {
        return;
    }
    const int32_t entry = m.table[u];
    const size_t unit_bytes = (m.cells == m.group) ? m.stride : (size_t(m.heads) * tm.unit_head_bytes);
    const char * src = nullptr;
    if (entry >= 0 && uint32_t(entry) < m.slots) {
        src = m.card + size_t(entry) * unit_bytes;
    } else if (entry <= -3 && m.stage != nullptr) {
        const uint32_t k = uint32_t(-3 - entry);
        if (k < m.stage_n) {
            src = m.stage + size_t(k) * unit_bytes;
        }
    }
    if (src != nullptr) {
        kv_tier_copy_bytes_aligned(out_buf + size_t(i) * out_stride, src, unit_bytes);
    }
}

bool ggml_backend_cuda_kv_tier_test_async_stage(
        ggml_backend_buffer_t buf, const ggml_tensor * tensor,
        const int32_t * unit_ids_host, uint32_t n_units,
        int32_t * out_table_entries, void * out_unit_bytes, size_t out_unit_stride) {
    if (!buf || !tensor || !unit_ids_host || n_units == 0 || !ggml_cuda_kv_tier_is_buft(buf->buft)) {
        return false;
    }
    auto * b = static_cast<kv_tier_buffer *>(buf->context);
    auto * e = kv_tier_entry(tensor);
    if (!e || !e->use_device_map || !e->device_map || !b->stage_stream || !b->prep_ready_ev || !b->stage_done_ev) {
        return false;
    }
    ggml_cuda_set_device(b->device);
    const size_t unit_total_bytes = size_t(e->map.base.heads) * e->map.unit_head_bytes;
    if (out_unit_bytes && out_unit_stride < unit_total_bytes) {
        return false;
    }

    // R3-M3: Drive the ACTUAL production ggml_cuda_kv_tier_prepare_strip() + ggml_cuda_kv_tier_join()
    // (or prepare_page for 128-cell records) on a real ggml_backend_cuda_context so removing the production
    // join fix WILL expose the race!
    ggml_backend_cuda_context ctx(b->device);
    const uint32_t upr = e->units_per_rec;

    // Build real device-local SJ-KVaRN desc + live list / F16 mask for the requested units
    const size_t desc_len = GGML_SJKVARN_DESC_N_ENTRIES;
    std::vector<int32_t> h_desc(desc_len, 0);
    h_desc[GGML_SJKVARN_DESC_S]     = 0;
    h_desc[GGML_SJKVARN_DESC_B]     = int32_t(e->records * e->map.base.group);
    h_desc[GGML_SJKVARN_DESC_G]     = int32_t(e->map.base.group);
    h_desc[GGML_SJKVARN_DESC_TABLE] = 0;

    int32_t * d_desc = nullptr;
    int32_t * d_ids  = nullptr;
    char    * d_out  = nullptr;
    CUDA_CHECK(cudaMalloc(&d_desc, desc_len * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_desc, h_desc.data(), desc_len * sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream()));
    CUDA_CHECK(cudaMalloc(&d_ids, n_units * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_ids, unit_ids_host, n_units * sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream()));
    if (out_unit_bytes) {
        CUDA_CHECK(cudaMalloc(&d_out, size_t(n_units) * unit_total_bytes));
        CUDA_CHECK(cudaMemsetAsync(d_out, 0, size_t(n_units) * unit_total_bytes, ctx.stream()));
    }

    if (e->map.base.cells == GGML_LSA_PAGE_CELLS) {
        // Production ggml_cuda_kv_tier_prepare_page() path with real F16 mask tensor!
        const int32_t mask_n = int32_t(e->records * e->map.base.group);
        std::vector<uint16_t> h_mask(size_t(mask_n), 0xFC00u); // -inf in FP16
        for (uint32_t i = 0; i < n_units; ++i) {
            const int32_t u = unit_ids_host[i];
            if (u >= 0 && uint32_t(u) < e->records) {
                h_mask[size_t(u) * e->map.base.group] = 0x0000u; // 0.0f unmasked!
            }
        }
        void * d_mask = nullptr;
        CUDA_CHECK(cudaMalloc(&d_mask, h_mask.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMemcpyAsync(d_mask, h_mask.data(), h_mask.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, ctx.stream()));

        ggml_tensor fake_q{};
        fake_q.ne[1] = 1;
        ggml_tensor fake_mask{};
        fake_mask.type  = GGML_TYPE_F16;
        fake_mask.ne[0] = mask_n;
        fake_mask.ne[1] = 1;
        fake_mask.ne[2] = 1;
        fake_mask.ne[3] = 1;
        fake_mask.nb[1] = size_t(mask_n) * sizeof(uint16_t);
        fake_mask.nb[2] = fake_mask.nb[1];
        fake_mask.data  = d_mask;
        ggml_tensor fake_desc{};
        fake_desc.type = GGML_TYPE_I32;
        fake_desc.data = d_desc;
        ggml_tensor fake_dst{};
        fake_dst.src[0] = &fake_q;
        fake_dst.src[3] = &fake_mask;
        fake_dst.src[5] = const_cast<ggml_tensor *>(tensor);
        fake_dst.src[6] = &fake_desc;

        ggml_cuda_kv_tier_prepare_page(ctx, &fake_dst);
        if (d_out) {
            kv_tier_test_consume_units_kernel<<<n_units, 128, 0, ctx.stream()>>>(
                    e->device_map, d_ids, n_units, d_out, unit_total_bytes);
        }
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        CUDA_CHECK(cudaFree(d_mask));
    } else {
        // Production ggml_cuda_kv_tier_prepare_strip() path with real live-record list!
        std::vector<int32_t> h_list(1 + n_units, 0);
        h_list[0] = int32_t(n_units);
        for (uint32_t i = 0; i < n_units; ++i) {
            const uint32_t rec = uint32_t(unit_ids_host[i]) / upr;
            const uint32_t sub = uint32_t(unit_ids_host[i]) % upr;
            h_list[1 + i] = int32_t((rec & 0xFFFFFFu) | ((1u << sub) << 24));
        }
        int32_t * d_list = nullptr;
        CUDA_CHECK(cudaMalloc(&d_list, h_list.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpyAsync(d_list, h_list.data(), h_list.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream()));

        ggml_cuda_kv_tier_prepare_strip(ctx, tensor, d_desc, d_list);
        if (d_out) {
            kv_tier_test_consume_units_kernel<<<n_units, 128, 0, ctx.stream()>>>(
                    e->device_map, d_ids, n_units, d_out, unit_total_bytes);
        }
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        CUDA_CHECK(cudaFree(d_list));
    }

    std::vector<int32_t> h_table(e->total_units);
    CUDA_CHECK(cudaMemcpy(h_table.data(), e->map.base.table, e->total_units * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (uint32_t i = 0; i < n_units; ++i) {
        const int32_t u = unit_ids_host[i];
        const int32_t entry = (u >= 0 && uint32_t(u) < e->total_units) ? h_table[u] : -1;
        if (out_table_entries) {
            out_table_entries[i] = entry;
        }
        if (out_unit_bytes) {
            char * dst = static_cast<char *>(out_unit_bytes) + size_t(i) * out_unit_stride;
            if (entry >= 0 || entry <= -3) {
                CUDA_CHECK(cudaMemcpy(dst, d_out + size_t(i) * unit_total_bytes, unit_total_bytes, cudaMemcpyDeviceToHost));
            } else if (u >= 0 && uint32_t(u) < e->total_units && e->host_cpu) {
                kv_tier_extract_unit_host(b, e, u, dst);
            }
        }
    }

    if (d_out) CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_desc));
    return true;
}

bool ggml_backend_cuda_kv_tier_test_paged_scores(
        ggml_backend_buffer_t buf, const ggml_tensor * tensor,
        const int32_t * logical_to_phys, uint32_t n_groups, const float * scores_host,
        uint32_t n_score_units, uint32_t score_unit_cells, uint32_t sink_cells,
        uint16_t * out_unit_imp, uint32_t n_out_units) {
    if (!buf || !tensor || !logical_to_phys || !scores_host || !out_unit_imp || n_groups == 0 || n_score_units == 0 ||
        !ggml_cuda_kv_tier_is_buft(buf->buft)) {
        return false;
    }
    auto * b = static_cast<kv_tier_buffer *>(buf->context);
    auto * e = kv_tier_entry(tensor);
    if (!e || !e->use_device_map || !e->map.unit_imp) {
        return false;
    }
    ggml_cuda_set_device(b->device);
    ggml_backend_cuda_context ctx(b->device);

    // R3-M3 + R3-H4: Drive the ACTUAL production bind_scores -> ingest_scores -> POISON/FREE score buffer ->
    // prepare_page (with real device-local paged desc!) -> unbind_scores pipeline!
    float * d_scores = nullptr;
    CUDA_CHECK(cudaMalloc(&d_scores, size_t(n_score_units) * sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(d_scores, scores_host, size_t(n_score_units) * sizeof(float), cudaMemcpyHostToDevice, ctx.stream()));

    ggml_tensor fake_scores{};
    fake_scores.type  = GGML_TYPE_F32;
    fake_scores.ne[0] = n_score_units;
    fake_scores.ne[1] = 1;
    fake_scores.nb[1] = size_t(n_score_units) * sizeof(float);
    fake_scores.data  = d_scores;

    ggml_backend_cuda_kv_tier_bind_scores(&fake_scores, tensor, score_unit_cells, sink_cells, /*paged=*/true);
    ggml_cuda_kv_tier_ingest_scores(ctx, &fake_scores);

    // R3-H4 proof: Poison AND free the score buffer BEFORE prepare_* runs!
    // Because ingest_scores reduced synchronously into persistent meta_pool (logical_unit_imp),
    // prepare_page MUST still scatter the exact original scores without touching freed memory!
    CUDA_CHECK(cudaMemsetAsync(d_scores, 0xFF, size_t(n_score_units) * sizeof(float), ctx.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    CUDA_CHECK(cudaFree(d_scores));
    fake_scores.data = nullptr;

    const size_t desc_len = GGML_SJKVARN_DESC_N_ENTRIES + size_t(n_groups);
    std::vector<int32_t> h_desc(desc_len, 0);
    h_desc[GGML_SJKVARN_DESC_S]     = int32_t(sink_cells);
    h_desc[GGML_SJKVARN_DESC_B]     = int32_t(sink_cells + n_groups * e->map.base.group);
    h_desc[GGML_SJKVARN_DESC_G]     = int32_t(e->map.base.group);
    h_desc[GGML_SJKVARN_DESC_TABLE] = 1;
    for (uint32_t g = 0; g < n_groups; ++g) {
        h_desc[GGML_SJKVARN_DESC_N_ENTRIES + g] = logical_to_phys[g];
    }
    int32_t * d_desc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_desc, desc_len * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_desc, h_desc.data(), desc_len * sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream()));

    const int32_t mask_n = int32_t(sink_cells + n_groups * e->map.base.group);
    std::vector<uint16_t> h_mask(size_t(mask_n), 0xFC00u);
    void * d_mask = nullptr;
    CUDA_CHECK(cudaMalloc(&d_mask, h_mask.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_mask, h_mask.data(), h_mask.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, ctx.stream()));

    ggml_tensor fake_q{};
    fake_q.ne[1] = 1;
    ggml_tensor fake_mask{};
    fake_mask.type  = GGML_TYPE_F16;
    fake_mask.ne[0] = mask_n;
    fake_mask.ne[1] = 1;
    fake_mask.ne[2] = 1;
    fake_mask.ne[3] = 1;
    fake_mask.nb[1] = size_t(mask_n) * sizeof(uint16_t);
    fake_mask.nb[2] = fake_mask.nb[1];
    fake_mask.data  = d_mask;
    ggml_tensor fake_desc{};
    fake_desc.type = GGML_TYPE_I32;
    fake_desc.data = d_desc;
    ggml_tensor fake_dst{};
    fake_dst.src[0] = &fake_q;
    fake_dst.src[3] = &fake_mask;
    fake_dst.src[5] = const_cast<ggml_tensor *>(tensor);
    fake_dst.src[6] = &fake_desc;

    ggml_cuda_kv_tier_prepare_page(ctx, &fake_dst);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));

    ggml_backend_cuda_kv_tier_unbind_scores(&fake_scores);

    const uint32_t copy_n = std::min(n_out_units, e->total_units);
    CUDA_CHECK(cudaMemcpy(out_unit_imp, e->map.unit_imp, copy_n * sizeof(uint16_t), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_mask));
    CUDA_CHECK(cudaFree(d_desc));
    return true;
}

// R4-B1: Two-context concurrent join isolation regression test!
// Context A launches async staging copy; Context B calls graph_begin on its own independent stream;
// verify Context B NEVER clears Context A's stage_pending, and Context A's join still completes with exact bytes!
bool ggml_backend_cuda_kv_tier_test_two_ctx_join(
        ggml_backend_buffer_t buf, const ggml_tensor * tensor,
        const int32_t * unit_ids_host, uint32_t n_units,
        int32_t * out_table_entries, void * out_unit_bytes, size_t out_unit_stride) {
    if (!buf || !tensor || !unit_ids_host || n_units == 0 || !ggml_cuda_kv_tier_is_buft(buf->buft)) {
        return false;
    }
    auto * b = static_cast<kv_tier_buffer *>(buf->context);
    auto * e = kv_tier_entry(tensor);
    if (!e || !e->use_device_map || !e->device_map || !b->stage_stream || !b->prep_ready_ev || !b->stage_done_ev) {
        return false;
    }
    ggml_cuda_set_device(b->device);
    const size_t unit_total_bytes = size_t(e->map.base.heads) * e->map.unit_head_bytes;
    if (out_unit_bytes && out_unit_stride < unit_total_bytes) {
        return false;
    }

    ggml_backend_cuda_context ctxA(b->device);
    ggml_backend_cuda_context ctxB(b->device);

    int32_t * d_ids = nullptr;
    char    * d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ids, n_units * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_ids, unit_ids_host, n_units * sizeof(int32_t), cudaMemcpyHostToDevice, ctxA.stream()));
    if (out_unit_bytes) {
        CUDA_CHECK(cudaMalloc(&d_out, size_t(n_units) * unit_total_bytes));
        CUDA_CHECK(cudaMemsetAsync(d_out, 0, size_t(n_units) * unit_total_bytes, ctxA.stream()));
    }

    // 1. Context A prepares & launches async staging copy on b->stage_stream (setting stage_owner_ctx = &ctxA).
    ggml_cuda_kv_tier_join(ctxA, tensor);
    if (e->map.base.stage_n > 0) {
        kv_tier_stage_reset_kernel<<<1, 256, 0, ctxA.stream()>>>(e->device_map);
        ++e->reset_launched;
    }
    kv_tier_begin_epoch_kernel<<<1, 256, 0, ctxA.stream()>>>(e->device_map);
    kv_tier_mark_units_body_kernel<<<1, 256, 0, ctxA.stream()>>>(e->device_map, d_ids, nullptr, n_units);
    kv_tier_assign_clock_kernel<<<1, 256, 0, ctxA.stream()>>>(e->device_map);
    ++e->assign_launched;
    kv_tier_launch_staged_copy(ctxA, b, e);
    kv_tier_launch_probation_save(ctxA.stream(), e, /*from_stage=*/false);
    kv_tier_copy_assigned_kernel<<<dim3(128, e->map.base.heads), 128, 0, ctxA.stream()>>>(e->device_map);

    // 2. Unrelated Context B enters BOTH graph_begin AND join on its OWN stream while Context A's staging is pending! (R5-M1)
    ggml_cuda_kv_tier_graph_begin(ctxB);
    ggml_cuda_kv_tier_join(ctxB, tensor);

    // Verify Context B did NOT steal Context A's stage_pending flag or owner!
    bool still_pending_for_A = false;
    {
        std::lock_guard<std::mutex> slock(b->stage_mtx);
        still_pending_for_A = (b->stage_pending && b->stage_owner_ctx == &ctxA);
    }

    // 3. Context A joins its own staging copy and immediately consumes staged bytes on ctxA.stream()!
    ggml_cuda_kv_tier_join(ctxA, tensor);
    kv_tier_launch_probation_save(ctxA.stream(), e, /*from_stage=*/true);
    bool cleared_after_A_join = false;
    {
        std::lock_guard<std::mutex> slock(b->stage_mtx);
        cleared_after_A_join = (!b->stage_pending && b->stage_owner_ctx == nullptr);
    }
    if (d_out) {
        kv_tier_test_consume_units_kernel<<<n_units, 128, 0, ctxA.stream()>>>(
                e->device_map, d_ids, n_units, d_out, unit_total_bytes);
    }
    CUDA_CHECK(cudaStreamSynchronize(ctxA.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctxB.stream()));

    std::vector<int32_t> h_table(e->total_units);
    CUDA_CHECK(cudaMemcpy(h_table.data(), e->map.base.table, e->total_units * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (uint32_t i = 0; i < n_units; ++i) {
        const int32_t u = unit_ids_host[i];
        const int32_t entry = (u >= 0 && uint32_t(u) < e->total_units) ? h_table[u] : -1;
        if (out_table_entries) {
            out_table_entries[i] = entry;
        }
        if (out_unit_bytes && (entry >= 0 || entry <= -3)) {
            char * dst = static_cast<char *>(out_unit_bytes) + size_t(i) * out_unit_stride;
            CUDA_CHECK(cudaMemcpy(dst, d_out + size_t(i) * unit_total_bytes, unit_total_bytes, cudaMemcpyDeviceToHost));
        }
    }
    if (d_out) CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_ids));
    return still_pending_for_A && cleared_after_A_join;
}

// R4-H1 + R5-M2: Strict DMA stage-ahead reseal invalidation regression test!
// Proves: (1) target_unit is staged & mirrored, (2) ahead DMA actually armed AND copied OLD bytes into e1->map.base.stage,
// (3) reseal+refresh bumps rec_gen, (4) prepare_page rejects stale slot 0 so re-stage lands in slot >= 1 (entry <= -4)
// and GPU consumer kernel directly reads 100% NEW bytes (never host fallback)!
bool ggml_backend_cuda_kv_tier_test_ahead_reseal(
        ggml_backend_buffer_t buf,
        const ggml_tensor * tensor_l0, const ggml_tensor * tensor_l1,
        uint32_t target_unit, const void * expected_old_record_bytes, const void * new_record_bytes,
        int32_t * out_table_entry, void * out_unit_bytes, size_t out_unit_stride) {
    if (!buf || !tensor_l0 || !tensor_l1 || !expected_old_record_bytes || !new_record_bytes ||
        !ggml_cuda_kv_tier_is_buft(buf->buft)) {
        return false;
    }
    auto * b  = static_cast<kv_tier_buffer *>(buf->context);
    auto * e0 = kv_tier_entry(tensor_l0);
    auto * e1 = kv_tier_entry(tensor_l1);
    if (!e0 || !e1 || !e1->use_device_map || !e1->device_map || !b->stage_buf2 ||
        e1->map.base.cells != GGML_LSA_PAGE_CELLS || target_unit >= e1->records || e1->map.base.stage_n < 2) {
        return false;
    }
    ggml_cuda_set_device(b->device);
    const size_t stride = b->type->spec.record_stride;
    if (out_unit_bytes && out_unit_stride < stride) {
        return false;
    }
    ggml_backend_cuda_context ctx(b->device);

    const int32_t mask_n = int32_t(e1->records * e1->map.base.group);
    std::vector<uint16_t> h_mask(size_t(mask_n), 0xFC00u);
    h_mask[size_t(target_unit) * e1->map.base.group] = 0x0000u;
    void * d_mask = nullptr;
    CUDA_CHECK(cudaMalloc(&d_mask, h_mask.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_mask, h_mask.data(), h_mask.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, ctx.stream()));

    std::vector<int32_t> h_desc(GGML_SJKVARN_DESC_N_ENTRIES, 0);
    h_desc[GGML_SJKVARN_DESC_S]     = 0;
    h_desc[GGML_SJKVARN_DESC_B]     = mask_n;
    h_desc[GGML_SJKVARN_DESC_G]     = int32_t(e1->map.base.group);
    h_desc[GGML_SJKVARN_DESC_TABLE] = 0;
    int32_t * d_desc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_desc, h_desc.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_desc, h_desc.data(), h_desc.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream()));

    ggml_tensor fake_q{}; fake_q.ne[1] = 1;
    ggml_tensor fake_mask{};
    fake_mask.type = GGML_TYPE_F16; fake_mask.ne[0] = mask_n; fake_mask.ne[1] = 1;
    fake_mask.ne[2] = 1; fake_mask.ne[3] = 1;
    fake_mask.nb[1] = size_t(mask_n) * sizeof(uint16_t); fake_mask.nb[2] = fake_mask.nb[1];
    fake_mask.data = d_mask;
    ggml_tensor fake_desc{}; fake_desc.type = GGML_TYPE_I32; fake_desc.data = d_desc;

    ggml_tensor dst0{};
    dst0.src[0] = &fake_q; dst0.src[3] = &fake_mask; dst0.src[5] = const_cast<ggml_tensor *>(tensor_l0); dst0.src[6] = &fake_desc;
    ggml_tensor dst1{};
    dst1.src[0] = &fake_q; dst1.src[3] = &fake_mask; dst1.src[5] = const_cast<ggml_tensor *>(tensor_l1); dst1.src[6] = &fake_desc;

    // Step 1: Run Layer 1 prepare_page once and PROVE target_unit was staged & mirrored!
    ggml_cuda_kv_tier_prepare_page(ctx, &dst1);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    int32_t entry_step1 = 0;
    CUDA_CHECK(cudaMemcpy(&entry_step1, e1->map.base.table + target_unit, sizeof(int32_t), cudaMemcpyDeviceToHost));
    const bool step1_staged = (entry_step1 <= -3) && (e1->ahead_mirror_host != nullptr && e1->ahead_mirror_host[0] >= 1);

    // Poison stage slot 0 before Step 2 so Step 2 proves ahead DMA actually copied OLD bytes into stage[0]!
    CUDA_CHECK(cudaMemsetAsync(e1->map.base.stage, 0x5A, stride, ctx.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));

    // Step 2: Layer 0 calls page_ahead -> MUST arm ahead AND DMA-copy OLD bytes into e1->map.base.stage[0]!
    ggml_cuda_kv_tier_page_ahead(ctx, &dst0);
    bool step2_armed = false;
    {
        std::lock_guard<std::mutex> slock(b->stage_mtx);
        step2_armed = (b->stage_pending && b->ahead_layer == e1->map.base.layer &&
                       e1->ahead_ctl_host != nullptr && e1->ahead_ctl_host[0] != 0);
    }
    // Wait on stage_stream ONLY to verify OLD bytes physically arrived in e1->map.base.stage[0] BEFORE reseal!
    CUDA_CHECK(cudaStreamSynchronize(b->stage_stream));
    std::vector<uint8_t> stage0_old(stride, 0);
    CUDA_CHECK(cudaMemcpy(stage0_old.data(), e1->map.base.stage, stride, cudaMemcpyDeviceToHost));
    const bool step2_old_dma_present = (std::memcmp(stage0_old.data(), expected_old_record_bytes, stride) == 0);

    // Step 3: BEFORE Layer 1 prepare runs, reseal target_unit on ctx.stream() with NEW bytes + refresh (bumps rec_gen)!
    uint8_t * seal_dst = ggml_cuda_kv_tier_seal_output(tensor_l1);
    CUDA_CHECK(cudaMemcpyAsync(seal_dst + size_t(target_unit) * stride, new_record_bytes, stride,
            cudaMemcpyHostToDevice, ctx.stream()));
    std::vector<int32_t> h_seal_desc(GGML_SJKVARN_DESC_N_ENTRIES, 0);
    h_seal_desc[GGML_SJKVARN_DESC_S]     = 0;
    h_seal_desc[GGML_SJKVARN_DESC_G]     = int32_t(e1->map.base.group);
    h_seal_desc[GGML_SJKVARN_DESC_B_OLD] = int32_t(target_unit * e1->map.base.group);
    h_seal_desc[GGML_SJKVARN_DESC_B]     = int32_t((target_unit + 1u) * e1->map.base.group);
    h_seal_desc[GGML_SJKVARN_DESC_TABLE] = 0;
    int32_t * d_seal_desc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_seal_desc, h_seal_desc.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_seal_desc, h_seal_desc.data(), h_seal_desc.size() * sizeof(int32_t),
            cudaMemcpyHostToDevice, ctx.stream()));
    ggml_tensor fake_seal_desc{}; fake_seal_desc.type = GGML_TYPE_I32; fake_seal_desc.data = d_seal_desc;
    ggml_tensor fake_seal_body = *tensor_l1;
    fake_seal_body.src[2] = &fake_seal_desc;
    ggml_set_op_params_i32(&fake_seal_body, 5, 1);
    ggml_cuda_kv_tier_refresh(ctx, &fake_seal_body);

    // Step 4: Layer 1 runs production prepare_page() + immediate consumer kernel -> MUST reject stale slot 0
    // (re-staging into slot >= 1, entry <= -4) and serve 100% NEW bytes directly from GPU stage!
    ggml_cuda_kv_tier_prepare_page(ctx, &dst1);

    int32_t * d_uid = nullptr;
    char    * d_out = nullptr;
    int32_t uid_h = int32_t(target_unit);
    CUDA_CHECK(cudaMalloc(&d_uid, sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_uid, &uid_h, sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream()));
    if (out_unit_bytes) {
        CUDA_CHECK(cudaMalloc(&d_out, stride));
        CUDA_CHECK(cudaMemsetAsync(d_out, 0, stride, ctx.stream()));
        kv_tier_test_consume_units_kernel<<<1, 128, 0, ctx.stream()>>>(e1->device_map, d_uid, 1, d_out, stride);
    }
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));

    int32_t entry = -1;
    CUDA_CHECK(cudaMemcpy(&entry, e1->map.base.table + target_unit, sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (out_table_entry) {
        *out_table_entry = entry;
    }
    // R5-M2: Require GPU-staged re-copy (NEVER fall back to host extract!) and prove stale slot 0 (-3) was NOT used!
    const bool step4_restaged_fresh = (entry <= -4);
    if (out_unit_bytes && d_out) {
        CUDA_CHECK(cudaMemcpy(out_unit_bytes, d_out, stride, cudaMemcpyDeviceToHost));
    }
    if (d_out) CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_uid));
    CUDA_CHECK(cudaFree(d_seal_desc));
    CUDA_CHECK(cudaFree(d_desc));
    CUDA_CHECK(cudaFree(d_mask));
    return step1_staged && step2_armed && step2_old_dma_present && step4_restaged_fresh;
}

// R5-B2 + R5-H4 + R6-M3 + R7-M3 + R7-M5: Deterministic ahead-ordering & strict slot <= -3 2-hit promotion test!
// 1. Proves deterministic busy-skip vs idle-arm guard (ZERO timing dependence, ZERO SM70 intrinsics):
//    - Outstanding reset (reset_done < reset_launched) -> page_ahead MUST skip (ahead_ctl_host[0] == 0).
//    - Outstanding assign (assign_done < assign_launched) -> page_ahead MUST skip (ahead_ctl_host[0] == 0).
//    - Matching counters -> page_ahead MUST arm (ahead_ctl_host[0] == 1).
//    - Back-to-back async loop without intermediate host sync finishes with exact counter parity.
// 2. Shifts working set from unit_a -> unit_b and verifies obsolete unit_a is dropped from ahead_mirror_host!
// 3. Enables 2-hit admission and tests a brand-new untouched cold unit_c:
//    - Initial table[unit_c] == -1 (cold)
//    - 1st hit -> table[unit_c] <= -3 (staged, NOT hot) & unit_c in ahead_mirror_host
//    - page_ahead -> ahead_ctl_host[0] == 1 & unit_c in ahead_applied_host
//    - 2nd hit directly from ahead slot <= -3 -> table[unit_c] >= 0 (promoted to hot VRAM slot!)
bool ggml_backend_cuda_kv_tier_test_async_ahead_order(
        ggml_backend_buffer_t buf,
        const ggml_tensor * tensor_l0, const ggml_tensor * tensor_l1,
        uint32_t unit_a, uint32_t unit_b, uint32_t unit_c) {
    if (!buf || !tensor_l0 || !tensor_l1 || !ggml_cuda_kv_tier_is_buft(buf->buft)) {
        return false;
    }
    auto * b  = static_cast<kv_tier_buffer *>(buf->context);
    auto * e0 = kv_tier_entry(tensor_l0);
    auto * e1 = kv_tier_entry(tensor_l1);
    if (!e0 || !e1 || !e1->use_device_map || !e1->device_map || !b->stage_buf2 ||
        e1->map.base.cells != GGML_LSA_PAGE_CELLS || unit_a >= e1->records || unit_b >= e1->records ||
        unit_c >= e1->records || unit_a == unit_b || unit_a == unit_c || unit_b == unit_c) {
        return false;
    }
    ggml_cuda_set_device(b->device);
    ggml_backend_cuda_context ctx(b->device);

    const int32_t mask_n = int32_t(e1->records * e1->map.base.group);
    auto make_mask = [&](uint32_t u) -> void * {
        std::vector<uint16_t> hm(size_t(mask_n), 0xFC00u);
        hm[size_t(u) * e1->map.base.group] = 0x0000u;
        void * dm = nullptr;
        CUDA_CHECK(cudaMalloc(&dm, hm.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMemcpyAsync(dm, hm.data(), hm.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, ctx.stream()));
        return dm;
    };
    void * d_mask_a = make_mask(unit_a);
    void * d_mask_b = make_mask(unit_b);
    void * d_mask_c = make_mask(unit_c);

    std::vector<int32_t> h_desc(GGML_SJKVARN_DESC_N_ENTRIES, 0);
    h_desc[GGML_SJKVARN_DESC_B] = mask_n;
    h_desc[GGML_SJKVARN_DESC_G] = int32_t(e1->map.base.group);
    int32_t * d_desc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_desc, h_desc.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_desc, h_desc.data(), h_desc.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream()));

    ggml_tensor fake_q{}; fake_q.ne[1] = 1;
    ggml_tensor fake_desc{}; fake_desc.type = GGML_TYPE_I32; fake_desc.data = d_desc;
    auto make_mask_t = [&](void * dm) {
        ggml_tensor mt{};
        mt.type = GGML_TYPE_F16; mt.ne[0] = mask_n; mt.ne[1] = 1; mt.ne[2] = 1; mt.ne[3] = 1;
        mt.nb[1] = size_t(mask_n) * sizeof(uint16_t); mt.nb[2] = mt.nb[1]; mt.data = dm;
        return mt;
    };
    ggml_tensor mask_ta = make_mask_t(d_mask_a);
    ggml_tensor mask_tb = make_mask_t(d_mask_b);
    ggml_tensor mask_tc = make_mask_t(d_mask_c);

    ggml_tensor dst0_a{}; dst0_a.src[0] = &fake_q; dst0_a.src[3] = &mask_ta; dst0_a.src[5] = const_cast<ggml_tensor *>(tensor_l0); dst0_a.src[6] = &fake_desc;
    ggml_tensor dst1_a{}; dst1_a.src[0] = &fake_q; dst1_a.src[3] = &mask_ta; dst1_a.src[5] = const_cast<ggml_tensor *>(tensor_l1); dst1_a.src[6] = &fake_desc;
    ggml_tensor dst1_b{}; dst1_b.src[0] = &fake_q; dst1_b.src[3] = &mask_tb; dst1_b.src[5] = const_cast<ggml_tensor *>(tensor_l1); dst1_b.src[6] = &fake_desc;
    ggml_tensor dst1_c{}; dst1_c.src[0] = &fake_q; dst1_c.src[3] = &mask_tc; dst1_c.src[5] = const_cast<ggml_tensor *>(tensor_l1); dst1_c.src[6] = &fake_desc;

    // 1a. Warmup unit_a & verify idle page_ahead arms cleanly!
    ggml_cuda_kv_tier_prepare_page(ctx, &dst1_a);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    ggml_cuda_kv_tier_page_ahead(ctx, &dst0_a);
    const bool idle_armed_ok = (e1->ahead_ctl_host[0] == 1);
    ggml_cuda_kv_tier_prepare_page(ctx, &dst1_a);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));

    // 1b. R7-M3 + R7-M5: 100% deterministic busy-skip guard check (no spin kernel, no timing race, SM50+ clean)!
    // Simulate an in-flight outstanding stage_reset (reset_done < reset_launched) -> page_ahead MUST skip!
    const uint32_t saved_r = e1->reset_launched;
    ++e1->reset_launched;
    ggml_cuda_kv_tier_page_ahead(ctx, &dst0_a);
    const bool busy_reset_skipped = (e1->ahead_ctl_host[0] == 0);
    e1->reset_launched = saved_r;
    // Simulate an in-flight outstanding assign_clock (assign_done < assign_launched) -> page_ahead MUST skip!
    const uint32_t saved_a = e1->assign_launched;
    ++e1->assign_launched;
    ggml_cuda_kv_tier_page_ahead(ctx, &dst0_a);
    const bool busy_assign_skipped = (e1->ahead_ctl_host[0] == 0);
    e1->assign_launched = saved_a;
    // With counters restored/matching -> page_ahead MUST immediately arm!
    ggml_cuda_kv_tier_page_ahead(ctx, &dst0_a);
    const bool idle_rearmed_after_skip = (e1->ahead_ctl_host[0] == 1);
    const bool busy_skipped_ok = busy_reset_skipped && busy_assign_skipped && idle_rearmed_after_skip;
    // Queue 4 back-to-back async resolves without intermediate sync!
    for (int iter = 0; iter < 4; ++iter) {
        ggml_cuda_kv_tier_prepare_page(ctx, &dst1_a);
        ggml_cuda_kv_tier_page_ahead(ctx, &dst0_a);
    }
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    CUDA_CHECK(cudaStreamSynchronize(b->stage_stream));
    const bool counts_match = (uint32_t(e1->ahead_ctl_host[1]) == e1->reset_launched &&
                               uint32_t(e1->ahead_ctl_host[2]) == e1->assign_launched);

    // 2. Working-set shift: arm unit_a ahead, then resolve ONLY unit_b -> obsolete unit_a MUST be dropped from mirror!
    ggml_cuda_kv_tier_page_ahead(ctx, &dst0_a);
    const bool re_armed_idle = (e1->ahead_ctl_host[0] == 1);
    ggml_cuda_kv_tier_prepare_page(ctx, &dst1_b);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    bool unit_a_dropped = true;
    bool unit_b_present = false;
    const int32_t mn = e1->ahead_mirror_host[0];
    for (int32_t i = 0; i < mn; ++i) {
        if (e1->ahead_mirror_host[1 + i] == int32_t(unit_a)) unit_a_dropped = false;
        if (e1->ahead_mirror_host[1 + i] == int32_t(unit_b)) unit_b_present = true;
    }

    // 3. R5-H4 + R6-M3: Enable 2-hit admission and test a BRAND-NEW untouched cold unit_c!
    ggml_backend_cuda_kv_tier_update_policy(buf, /*protect=*/1u, /*admit_2hit=*/true, /*sink_units=*/1u);
    int32_t tbl_c0 = 0, tbl_c1 = 0, tbl_c2 = -1;
    CUDA_CHECK(cudaMemcpy(&tbl_c0, e1->map.base.table + unit_c, sizeof(int32_t), cudaMemcpyDeviceToHost));
    const bool c_starts_cold = (tbl_c0 == -1);
    // 1st hit on untouched unit_c -> MUST stay in stage (<= -3), NOT promoted on 1st hit!
    ggml_cuda_kv_tier_prepare_page(ctx, &dst1_c);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    CUDA_CHECK(cudaMemcpy(&tbl_c1, e1->map.base.table + unit_c, sizeof(int32_t), cudaMemcpyDeviceToHost));
    const bool c_first_hit_staged = (tbl_c1 <= -3);
    // Arm ahead -> unit_c MUST be armed into ahead_applied_host!
    ggml_cuda_kv_tier_page_ahead(ctx, &dst0_a);
    bool c_ahead_armed = (e1->ahead_ctl_host[0] == 1);
    bool c_in_applied = false;
    for (int32_t i = 0; i < e1->ahead_applied_host[0]; ++i) {
        if (e1->ahead_applied_host[1 + i] == int32_t(unit_c)) { c_in_applied = true; }
    }
    // 2nd hit directly on ahead-staged unit_c (slot <= -3) -> MUST promote to hot VRAM slot (>= 0)!
    ggml_cuda_kv_tier_prepare_page(ctx, &dst1_c);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    CUDA_CHECK(cudaMemcpy(&tbl_c2, e1->map.base.table + unit_c, sizeof(int32_t), cudaMemcpyDeviceToHost));
    const bool promoted_2hit = (tbl_c2 >= 0);

    CUDA_CHECK(cudaFree(d_desc));
    CUDA_CHECK(cudaFree(d_mask_c));
    CUDA_CHECK(cudaFree(d_mask_b));
    CUDA_CHECK(cudaFree(d_mask_a));
    return idle_armed_ok && busy_skipped_ok && counts_match && re_armed_idle &&
           unit_a_dropped && unit_b_present &&
           c_starts_cold && c_first_hit_staged && c_ahead_armed && c_in_applied && promoted_2hit;
}

// R6-B1: Exact CUDA-graph capture/launch accounting handshake regression test!
// Exercises: eager warmup -> whole-graph capture & first launch -> unchunked replay WITHOUT ahead_replay_cut ->
// chunked capture (2 chunks) & replay -> trim -> ctx_destroy, verifying exact reset_done == reset_launched
// and assign_done == assign_launched and successful page_ahead arming after EVERY phase!
bool ggml_backend_cuda_kv_tier_test_graph_handshake(
        ggml_backend_buffer_t buf,
        const ggml_tensor * tensor_l0, const ggml_tensor * tensor_l1,
        uint32_t unit_a) {
    if (!buf || !tensor_l0 || !tensor_l1 || !ggml_cuda_kv_tier_is_buft(buf->buft)) {
        return false;
    }
    auto * b  = static_cast<kv_tier_buffer *>(buf->context);
    auto * e0 = kv_tier_entry(tensor_l0);
    auto * e1 = kv_tier_entry(tensor_l1);
    if (!e0 || !e1 || !e1->use_device_map || !e1->device_map || !b->stage_buf2 ||
        e1->map.base.cells != GGML_LSA_PAGE_CELLS || unit_a >= e1->records) {
        return false;
    }
    ggml_cuda_set_device(b->device);
    ggml_backend_cuda_context ctx(b->device);

    const int32_t mask_n = int32_t(e1->records * e1->map.base.group);
    std::vector<uint16_t> hm(size_t(mask_n), 0xFC00u);
    // Enable more units than e1->map.base.slots (slots + 2, including unit_a) so at least 2 cold
    // units remain staged in ahead_mirror_host across Phase 1+2+3 replays, ensuring Phase 3->4
    // genuinely exercises ggml_cuda_kv_tier_page_ahead() arming and chunk-1 capture consumption.
    const uint32_t need_active = std::min<uint32_t>(e1->records, e1->map.base.slots + 2u);
    hm[size_t(unit_a) * e1->map.base.group] = 0x0000u;
    uint32_t enabled = 1u;
    for (uint32_t r = 0; r < e1->records && enabled < need_active; ++r) {
        if (r == unit_a) {
            continue;
        }
        hm[size_t(r) * e1->map.base.group] = 0x0000u;
        ++enabled;
    }
    void * d_mask = nullptr;
    CUDA_CHECK(cudaMalloc(&d_mask, hm.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_mask, hm.data(), hm.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, ctx.stream()));

    std::vector<int32_t> h_desc(GGML_SJKVARN_DESC_N_ENTRIES, 0);
    h_desc[GGML_SJKVARN_DESC_B] = mask_n;
    h_desc[GGML_SJKVARN_DESC_G] = int32_t(e1->map.base.group);
    int32_t * d_desc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_desc, h_desc.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_desc, h_desc.data(), h_desc.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream()));

    ggml_tensor fake_q{}; fake_q.ne[1] = 1;
    ggml_tensor fake_desc{}; fake_desc.type = GGML_TYPE_I32; fake_desc.data = d_desc;
    ggml_tensor mask_t{};
    mask_t.type = GGML_TYPE_F16; mask_t.ne[0] = mask_n; mask_t.ne[1] = 1; mask_t.ne[2] = 1; mask_t.ne[3] = 1;
    mask_t.nb[1] = size_t(mask_n) * sizeof(uint16_t); mask_t.nb[2] = mask_t.nb[1]; mask_t.data = d_mask;
    ggml_tensor dst0{}; dst0.src[0] = &fake_q; dst0.src[3] = &mask_t; dst0.src[5] = const_cast<ggml_tensor *>(tensor_l0); dst0.src[6] = &fake_desc;
    ggml_tensor dst1{}; dst1.src[0] = &fake_q; dst1.src[3] = &mask_t; dst1.src[5] = const_cast<ggml_tensor *>(tensor_l1); dst1.src[6] = &fake_desc;

    auto check_synced = [&](const kv_tier_tensor * e) -> bool {
        return uint32_t(e->ahead_ctl_host[1]) == e->reset_launched &&
               uint32_t(e->ahead_ctl_host[2]) == e->assign_launched;
    };

    // Phase 1: Eager warmup
    ggml_cuda_kv_tier_prepare_page(ctx, &dst0);
    ggml_cuda_kv_tier_prepare_page(ctx, &dst1);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    bool ok = check_synced(e0) && check_synced(e1);

    // Phase 2: Whole-graph capture + first launch (mirrors ggml-cuda.cu:24270 -> 24338)
    int fake_graph_token = 0;
    ggml_cuda_kv_tier_graph_begin(ctx);
    CUDA_CHECK(cudaStreamBeginCapture(ctx.stream(), cudaStreamCaptureModeRelaxed));
    ggml_cuda_kv_tier_prepare_page(ctx, &dst0);
    ggml_cuda_kv_tier_prepare_page(ctx, &dst1);
    cudaGraph_t g_whole = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(ctx.stream(), &g_whole));
    ggml_cuda_kv_tier_capture_commit(ctx, &fake_graph_token, 0);
    cudaGraphExec_t exec_whole = nullptr;
    CUDA_CHECK(cudaGraphInstantiate(&exec_whole, g_whole, nullptr, nullptr, 0));
    ggml_cuda_kv_tier_on_graph_launch(ctx, &fake_graph_token, 0);
    CUDA_CHECK(cudaGraphLaunch(exec_whole, ctx.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    ok = ok && check_synced(e0) && check_synced(e1);

    // Phase 3: Unchunked replay WITHOUT ahead_replay_cut (mirrors lsa_ahead_graphs() == false!)
    for (int r = 0; r < 3; ++r) {
        ggml_cuda_kv_tier_on_graph_launch(ctx, &fake_graph_token, 0);
        CUDA_CHECK(cudaGraphLaunch(exec_whole, ctx.stream()));
    }
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    ok = ok && check_synced(e0) && check_synced(e1);
    // Verify ahead arming STILL works immediately after graph capture + replay (no counter desync!)
    ggml_cuda_kv_tier_page_ahead(ctx, &dst0);
    ok = ok && (e1->ahead_ctl_host[0] == 1);

    // Phase 4: Chunked capture (chunk 0 = dst0, chunk 1 = dst1) + chunked replay!
    // Consume the armed ahead on dst1 inside chunk 1's first capture launch!
    cudaGraph_t g_c0 = nullptr, g_c1 = nullptr;
    cudaGraphExec_t exec_c0 = nullptr, exec_c1 = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(ctx.stream(), cudaStreamCaptureModeRelaxed));
    ggml_cuda_kv_tier_prepare_page(ctx, &dst0);
    CUDA_CHECK(cudaStreamEndCapture(ctx.stream(), &g_c0));
    ggml_cuda_kv_tier_capture_commit(ctx, &fake_graph_token, 0);
    CUDA_CHECK(cudaGraphInstantiate(&exec_c0, g_c0, nullptr, nullptr, 0));
    ggml_cuda_kv_tier_on_graph_launch(ctx, &fake_graph_token, 0);
    CUDA_CHECK(cudaGraphLaunch(exec_c0, ctx.stream()));

    CUDA_CHECK(cudaStreamBeginCapture(ctx.stream(), cudaStreamCaptureModeRelaxed));
    ggml_cuda_kv_tier_prepare_page(ctx, &dst1);
    CUDA_CHECK(cudaStreamEndCapture(ctx.stream(), &g_c1));
    ggml_cuda_kv_tier_capture_commit(ctx, &fake_graph_token, 1);
    CUDA_CHECK(cudaGraphInstantiate(&exec_c1, g_c1, nullptr, nullptr, 0));
    ggml_cuda_kv_tier_join(ctx, tensor_l1);
    ggml_cuda_kv_tier_on_graph_launch(ctx, &fake_graph_token, 1);
    CUDA_CHECK(cudaGraphLaunch(exec_c1, ctx.stream()));
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    ok = ok && check_synced(e0) && check_synced(e1);

    // Replay chunk 0 + chunk 1 twice!
    for (int r = 0; r < 2; ++r) {
        ggml_cuda_kv_tier_on_graph_launch(ctx, &fake_graph_token, 0);
        CUDA_CHECK(cudaGraphLaunch(exec_c0, ctx.stream()));
        ggml_cuda_kv_tier_on_graph_launch(ctx, &fake_graph_token, 1);
        CUDA_CHECK(cudaGraphLaunch(exec_c1, ctx.stream()));
    }
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    ok = ok && check_synced(e0) && check_synced(e1);

    ggml_cuda_kv_tier_on_graph_trim(&fake_graph_token, 0);
    ggml_cuda_kv_tier_on_ctx_destroy(&ctx);
    CUDA_CHECK(cudaGraphExecDestroy(exec_c1));
    CUDA_CHECK(cudaGraphExecDestroy(exec_c0));
    CUDA_CHECK(cudaGraphDestroy(g_c1));
    CUDA_CHECK(cudaGraphDestroy(g_c0));
    CUDA_CHECK(cudaGraphExecDestroy(exec_whole));
    CUDA_CHECK(cudaGraphDestroy(g_whole));
    CUDA_CHECK(cudaFree(d_desc));
    CUDA_CHECK(cudaFree(d_mask));
    return ok;
}

// R6-H1: Production QSA prepare_qsa test for BOTH src[7] union_ids AND Split-K kv_rows + counts + packed I32 mask!
bool ggml_backend_cuda_kv_tier_test_qsa_prepare(
        ggml_backend_buffer_t buf, const ggml_tensor * tensor, bool use_kv_rows,
        const int32_t * cell_positions_host, uint32_t n_positions,
        uint32_t * out_ctl3, int32_t * out_table_entries,
        void * out_unit_bytes, size_t out_unit_stride) {
    if (!buf || !tensor || !cell_positions_host || n_positions == 0 || !ggml_cuda_kv_tier_is_buft(buf->buft)) {
        return false;
    }
    auto * b = static_cast<kv_tier_buffer *>(buf->context);
    auto * e = kv_tier_entry(tensor);
    if (!e || !e->use_device_map || !e->device_map || e->map.base.cells != GGML_QSA_PAGE_CELLS) {
        return false;
    }
    ggml_cuda_set_device(b->device);
    ggml_backend_cuda_context ctx(b->device);

    const int32_t mask_n = int32_t(e->records * e->map.base.group);
    std::vector<int32_t> h_desc(GGML_SJKVARN_DESC_N_ENTRIES, 0);
    h_desc[GGML_SJKVARN_DESC_B] = mask_n;
    h_desc[GGML_SJKVARN_DESC_N] = mask_n;
    h_desc[GGML_SJKVARN_DESC_G] = int32_t(e->map.base.group);
    int32_t * d_desc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_desc, h_desc.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_desc, h_desc.data(), h_desc.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream()));

    ggml_tensor fake_q{}; fake_q.ne[0] = 1; fake_q.ne[1] = 1; fake_q.ne[2] = 1; fake_q.ne[3] = 1;
    ggml_tensor fake_desc{}; fake_desc.type = GGML_TYPE_I32; fake_desc.data = d_desc;
    ggml_tensor dst{};
    dst.op     = GGML_OP_FLASH_ATTN_EXT;
    dst.src[0] = &fake_q;
    dst.src[5] = const_cast<ggml_tensor *>(tensor);
    dst.src[6] = &fake_desc;

    int32_t * d_ids = nullptr;
    int32_t * d_counts = nullptr;
    void * d_mask = nullptr;
    ggml_tensor ids_t{};
    ggml_tensor counts_t{};
    ggml_tensor mask_t{};

    const size_t unit_total_bytes = size_t(e->map.base.heads) * e->map.unit_head_bytes;
    const uint32_t P = std::max<uint32_t>(1u, e->map.base.group / GGML_QSA_PAGE_CELLS);

    // R7-M2: Verify every requested target page starts COLD (table == -1) so prepare_qsa MUST actually mark & load it!
    for (uint32_t i = 0; i < n_positions; ++i) {
        const int pos = cell_positions_host[i];
        if (pos < 0 || pos >= mask_n) {
            CUDA_CHECK(cudaFree(d_desc));
            return false;
        }
        const uint32_t page = (uint32_t(pos) / e->map.base.group) * P + ((uint32_t(pos) % e->map.base.group) / GGML_QSA_PAGE_CELLS);
        int32_t pre_entry = 0;
        CUDA_CHECK(cudaMemcpy(&pre_entry, e->map.base.table + page, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (pre_entry != -1) {
            CUDA_CHECK(cudaFree(d_desc));
            return false;
        }
    }

    // R7-M2: For kv_rows route, include TWO distinct cold decoys exercising mask exclusion & counts exclusion INDEPENDENTLY!
    int32_t decoy_masked_pos   = -1;
    int32_t decoy_over_cnt_pos = -1;
    uint32_t decoy_masked_page   = UINT32_MAX;
    uint32_t decoy_over_cnt_page = UINT32_MAX;
    if (use_kv_rows && e->records >= 4u) {
        decoy_masked_pos    = int32_t((e->records - 2u) * e->map.base.group);
        decoy_over_cnt_pos  = int32_t((e->records - 1u) * e->map.base.group);
        decoy_masked_page   = (e->records - 2u) * P;
        decoy_over_cnt_page = (e->records - 1u) * P;
        int32_t d0 = 0, d1 = 0;
        CUDA_CHECK(cudaMemcpy(&d0, e->map.base.table + decoy_masked_page, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&d1, e->map.base.table + decoy_over_cnt_page, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (d0 != -1 || d1 != -1) {
            CUDA_CHECK(cudaFree(d_desc));
            return false;
        }
    }

    if (use_kv_rows) {
        // Layout: [0..n_positions-1] = live targets (j < cnt, mask bit = 1)
        //         [n_positions]      = decoy_masked_pos (j < cnt, mask bit = 0 -> excluded ONLY by packed I32 mask!)
        //         [n_positions + 1]  = decoy_over_cnt_pos (j >= cnt, mask bit = 1 -> excluded ONLY by counts!)
        const uint32_t n_res = n_positions + 2u;
        std::vector<int32_t> h_rows(n_res, 0);
        for (uint32_t i = 0; i < n_positions; ++i) { h_rows[i] = cell_positions_host[i]; }
        h_rows[n_positions]      = decoy_masked_pos;
        h_rows[n_positions + 1u] = decoy_over_cnt_pos;
        CUDA_CHECK(cudaMalloc(&d_ids, n_res * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpyAsync(d_ids, h_rows.data(), n_res * sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream()));

        const int32_t cnt_val = int32_t(n_positions + 1u); // includes decoy_masked_pos, excludes decoy_over_cnt_pos!
        CUDA_CHECK(cudaMalloc(&d_counts, sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpyAsync(d_counts, &cnt_val, sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream()));

        const size_t n_words = (n_res + 31u) / 32u;
        std::vector<uint32_t> h_mask(n_words, 0u);
        for (uint32_t i = 0; i < n_positions; ++i) { h_mask[i >> 5] |= (1u << (i & 31u)); }
        // Bit n_positions stays 0 (excludes decoy_masked_pos via mask ONLY!)
        // Bit n_positions + 1 is SET to 1 (so decoy_over_cnt_pos is excluded via counts ONLY!)
        h_mask[(n_positions + 1u) >> 5] |= (1u << ((n_positions + 1u) & 31u));
        CUDA_CHECK(cudaMalloc(&d_mask, n_words * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemcpyAsync(d_mask, h_mask.data(), n_words * sizeof(uint32_t), cudaMemcpyHostToDevice, ctx.stream()));

        ids_t.type = GGML_TYPE_I32; ids_t.ne[0] = n_res; ids_t.ne[1] = 1; ids_t.ne[2] = 1; ids_t.ne[3] = 1;
        ids_t.nb[0] = sizeof(int32_t); ids_t.nb[1] = n_res * sizeof(int32_t); ids_t.data = d_ids;
        counts_t.type = GGML_TYPE_I32; counts_t.ne[0] = 1; counts_t.ne[1] = 1; counts_t.ne[2] = 1; counts_t.ne[3] = 1;
        counts_t.nb[0] = sizeof(int32_t); counts_t.nb[1] = sizeof(int32_t); counts_t.nb[2] = sizeof(int32_t); counts_t.nb[3] = sizeof(int32_t);
        counts_t.data = d_counts;
        mask_t.type = GGML_TYPE_I32; mask_t.ne[0] = int64_t(n_words); mask_t.ne[1] = 1; mask_t.ne[2] = 1; mask_t.ne[3] = 1;
        mask_t.nb[0] = sizeof(uint32_t); mask_t.nb[1] = n_words * sizeof(uint32_t);
        mask_t.nb[2] = mask_t.nb[1]; mask_t.nb[3] = mask_t.nb[1]; mask_t.data = d_mask;

        dst.src[3] = &mask_t;
        dst.src[7] = nullptr; // Split-K kv_rows route has src[7] == nullptr!
        dst.src[9] = &ids_t;  // ggml_flash_attn_ext_get_kv_rows reads src[9] (I32)
        ggml_flash_attn_ext_set_kv_rows_counts(&dst, &counts_t);
    } else {
        CUDA_CHECK(cudaMalloc(&d_ids, n_positions * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpyAsync(d_ids, cell_positions_host, n_positions * sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream()));
        std::vector<uint16_t> h_mask(size_t(mask_n), 0xFC00u);
        for (uint32_t i = 0; i < n_positions; ++i) {
            if (cell_positions_host[i] >= 0 && cell_positions_host[i] < mask_n) {
                h_mask[size_t(cell_positions_host[i])] = 0x0000u;
            }
        }
        CUDA_CHECK(cudaMalloc(&d_mask, h_mask.size() * sizeof(uint16_t)));
        CUDA_CHECK(cudaMemcpyAsync(d_mask, h_mask.data(), h_mask.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, ctx.stream()));

        ids_t.type = GGML_TYPE_I32; ids_t.ne[0] = n_positions; ids_t.ne[1] = 1;
        ids_t.nb[0] = sizeof(int32_t); ids_t.nb[1] = n_positions * sizeof(int32_t); ids_t.data = d_ids;
        mask_t.type = GGML_TYPE_F16; mask_t.ne[0] = mask_n; mask_t.ne[1] = 1; mask_t.ne[2] = 1; mask_t.ne[3] = 1;
        mask_t.nb[0] = sizeof(uint16_t); mask_t.nb[1] = size_t(mask_n) * sizeof(uint16_t); mask_t.data = d_mask;

        dst.src[3] = &mask_t;
        dst.src[7] = &ids_t;
    }

    ggml_cuda_kv_tier_prepare_qsa(ctx, &dst);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));

    uint32_t ctl3 = 0u;
    CUDA_CHECK(cudaMemcpy(&ctl3, e->map.base.ctl + 3, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (out_ctl3) { *out_ctl3 = ctl3; }

    bool decoys_excluded = true;
    if (use_kv_rows && decoy_masked_page < e->total_units && decoy_over_cnt_page < e->total_units) {
        int32_t dm = 0, dc = 0;
        CUDA_CHECK(cudaMemcpy(&dm, e->map.base.table + decoy_masked_page, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&dc, e->map.base.table + decoy_over_cnt_page, sizeof(int32_t), cudaMemcpyDeviceToHost));
        decoys_excluded = (dm == -1 && dc == -1);
    }

    for (uint32_t i = 0; i < n_positions; ++i) {
        const int pos = cell_positions_host[i];
        const uint32_t g = uint32_t(pos) / e->map.base.group;
        const uint32_t sub = (uint32_t(pos) % e->map.base.group) / GGML_QSA_PAGE_CELLS;
        const uint32_t page = g * P + sub;
        int32_t entry = -1;
        CUDA_CHECK(cudaMemcpy(&entry, e->map.base.table + page, sizeof(int32_t), cudaMemcpyDeviceToHost));
        if (out_table_entries) { out_table_entries[i] = entry; }
        if (out_unit_bytes && out_unit_stride >= unit_total_bytes) {
            char * dst_u = static_cast<char *>(out_unit_bytes) + size_t(i) * out_unit_stride;
            if (entry >= 0) {
                CUDA_CHECK(cudaMemcpy(dst_u, e->map.base.card + size_t(entry) * unit_total_bytes, unit_total_bytes, cudaMemcpyDeviceToHost));
            } else if (entry <= -3 && e->map.base.stage != nullptr) {
                const uint32_t st_idx = uint32_t(-(entry + 3));
                CUDA_CHECK(cudaMemcpy(dst_u, e->map.base.stage + size_t(st_idx) * unit_total_bytes, unit_total_bytes, cudaMemcpyDeviceToHost));
            } else {
                std::memset(dst_u, 0, unit_total_bytes);
            }
        }
    }

    CUDA_CHECK(cudaFree(d_mask));
    if (d_counts) { CUDA_CHECK(cudaFree(d_counts)); }
    CUDA_CHECK(cudaFree(d_ids));
    CUDA_CHECK(cudaFree(d_desc));
    return decoys_excluded;
}

// R6-M1: Multi-user QSA concatenated pool-score ingestion & per-stream physical scatter regression test!
bool ggml_backend_cuda_kv_tier_test_qsa_multi_stream_scores(
        ggml_backend_buffer_t buf, const ggml_tensor * tensor,
        const int32_t * seq0_rec_table, const int32_t * seq1_rec_table, uint32_t n_groups_each,
        uint32_t sink_cells, uint16_t * out_seq0_imp, uint16_t * out_seq1_imp, uint32_t n_units_each) {
    if (!buf || !tensor || !seq0_rec_table || !seq1_rec_table || n_groups_each == 0 ||
        !out_seq0_imp || !out_seq1_imp || !ggml_cuda_kv_tier_is_buft(buf->buft)) {
        return false;
    }
    auto * b = static_cast<kv_tier_buffer *>(buf->context);
    auto * e = kv_tier_entry(tensor);
    if (!e || !e->use_device_map || !e->device_map || !e->map.unit_imp ||
        e->map.base.cells != GGML_QSA_PAGE_CELLS) {
        return false;
    }
    ggml_cuda_set_device(b->device);
    ggml_backend_cuda_context ctx(b->device);

    const uint32_t kpool = GGML_QSA_PAGE_CELLS;
    const uint32_t G = e->map.base.group;
    const uint32_t P = std::max<uint32_t>(1u, G / kpool);
    const uint32_t n_pool_each = n_groups_each * P;
    const uint32_t n_pool_tot  = 2u * n_pool_each;
    const uint32_t n_kv_per_seq = sink_cells + n_groups_each * G;

    // Build concatenated [n_pool_tot, 2] score tensor:
    //   Row 0 (Seq 0): pools [0..n_pool_each) = +12.0f (high!), pools [n_pool_each..2*n_pool_each) = -INF
    //   Row 1 (Seq 1): pools [0..n_pool_each) = -INF,           pools [n_pool_each..2*n_pool_each) = -12.0f (low!)
    // And pool_idxs [kpool, n_pool_tot] mapping BOTH sequences' pools to identical local_cells [sink_cells, n_kv_per_seq)!
    std::vector<float> h_scores(size_t(n_pool_tot) * 2u, -INFINITY);
    std::vector<int32_t> h_pidxs(size_t(n_pool_tot) * kpool, int32_t(n_kv_per_seq));
    for (uint32_t i = 0; i < n_pool_each; ++i) {
        const int32_t lc = int32_t(sink_cells + i * kpool);
        h_scores[0 * n_pool_tot + i]               =  12.0f;
        h_scores[1 * n_pool_tot + n_pool_each + i] = -12.0f;
        for (uint32_t k = 0; k < kpool; ++k) {
            h_pidxs[size_t(i) * kpool + k]               = lc + int32_t(k);
            h_pidxs[size_t(n_pool_each + i) * kpool + k] = lc + int32_t(k);
        }
    }

    float * d_scores = nullptr;
    int32_t * d_pidxs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_scores, h_scores.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pidxs,  h_pidxs.size()  * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_scores, h_scores.data(), h_scores.size() * sizeof(float), cudaMemcpyHostToDevice, ctx.stream()));
    CUDA_CHECK(cudaMemcpyAsync(d_pidxs,  h_pidxs.data(),  h_pidxs.size()  * sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream()));

    ggml_tensor t_scores{};
    t_scores.type = GGML_TYPE_F32; t_scores.ne[0] = n_pool_tot; t_scores.ne[1] = 2;
    t_scores.nb[0] = sizeof(float); t_scores.nb[1] = size_t(n_pool_tot) * sizeof(float); t_scores.data = d_scores;
    ggml_tensor t_pidxs{};
    t_pidxs.type = GGML_TYPE_I32; t_pidxs.ne[0] = kpool; t_pidxs.ne[1] = n_pool_tot;
    t_pidxs.nb[0] = sizeof(int32_t); t_pidxs.nb[1] = size_t(kpool) * sizeof(int32_t); t_pidxs.data = d_pidxs;

    // Bind & ingest ONCE for the whole 2-stream ubatch!
    ggml_backend_cuda_kv_tier_bind_qsa_scores(&t_scores, tensor, kpool, sink_cells, /*paged=*/true,
            &t_pidxs, nullptr, -1, n_kv_per_seq);
    ggml_cuda_kv_tier_ingest_scores(ctx, &t_scores);

    // Prepare Stream 0 (tok0=0, nr=1) and Stream 1 (tok0=1, nr=1) with their disjoint physical record tables!
    auto make_desc = [&](const int32_t * rtbl) -> int32_t * {
        std::vector<int32_t> hd(GGML_SJKVARN_DESC_N_ENTRIES + n_groups_each, 0);
        hd[GGML_SJKVARN_DESC_S] = int32_t(sink_cells);
        hd[GGML_SJKVARN_DESC_B] = int32_t(n_kv_per_seq);
        hd[GGML_SJKVARN_DESC_N] = int32_t(n_kv_per_seq);
        hd[GGML_SJKVARN_DESC_G] = int32_t(G);
        hd[GGML_SJKVARN_DESC_TABLE] = 1;
        for (uint32_t g = 0; g < n_groups_each; ++g) { hd[GGML_SJKVARN_DESC_N_ENTRIES + g] = rtbl[g]; }
        int32_t * dd = nullptr;
        CUDA_CHECK(cudaMalloc(&dd, hd.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpyAsync(dd, hd.data(), hd.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream()));
        return dd;
    };
    int32_t * d_desc0 = make_desc(seq0_rec_table);
    int32_t * d_desc1 = make_desc(seq1_rec_table);

    // Minimal valid union_ids [1, 2] + F16 mask so prepare_qsa runs its real score-flush + CLOCK path for both streams!
    int32_t h_uid[2] = { int32_t(sink_cells), int32_t(sink_cells) };
    int32_t * d_uid = nullptr;
    CUDA_CHECK(cudaMalloc(&d_uid, sizeof(h_uid)));
    CUDA_CHECK(cudaMemcpyAsync(d_uid, h_uid, sizeof(h_uid), cudaMemcpyHostToDevice, ctx.stream()));
    std::vector<uint16_t> h_mask(size_t(n_kv_per_seq), 0x0000u);
    void * d_mask = nullptr;
    CUDA_CHECK(cudaMalloc(&d_mask, h_mask.size() * sizeof(uint16_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_mask, h_mask.data(), h_mask.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, ctx.stream()));

    ggml_tensor fake_q{}; fake_q.ne[1] = 1; fake_q.ne[3] = 1;
    ggml_tensor t_mask{}; t_mask.type = GGML_TYPE_F16; t_mask.ne[0] = n_kv_per_seq; t_mask.ne[1] = 1;
    t_mask.nb[1] = size_t(n_kv_per_seq) * sizeof(uint16_t); t_mask.data = d_mask;
    ggml_tensor uid_parent{}; uid_parent.type = GGML_TYPE_I32; uid_parent.ne[0] = 1; uid_parent.ne[1] = 2;
    uid_parent.nb[0] = sizeof(int32_t); uid_parent.nb[1] = sizeof(int32_t); uid_parent.data = d_uid;
    ggml_tensor uid_s0 = uid_parent; uid_s0.ne[1] = 1; uid_s0.view_src = &uid_parent; uid_s0.view_offs = 0;
    ggml_tensor uid_s1 = uid_parent; uid_s1.ne[1] = 1; uid_s1.view_src = &uid_parent; uid_s1.view_offs = uid_parent.nb[1]; uid_s1.data = d_uid + 1;
    ggml_tensor desc_t0{}; desc_t0.type = GGML_TYPE_I32; desc_t0.data = d_desc0;
    ggml_tensor desc_t1{}; desc_t1.type = GGML_TYPE_I32; desc_t1.data = d_desc1;

    ggml_tensor dst0{}; dst0.src[0] = &fake_q; dst0.src[3] = &t_mask; dst0.src[5] = const_cast<ggml_tensor *>(tensor); dst0.src[6] = &desc_t0; dst0.src[7] = &uid_s0;
    ggml_tensor dst1{}; dst1.src[0] = &fake_q; dst1.src[3] = &t_mask; dst1.src[5] = const_cast<ggml_tensor *>(tensor); dst1.src[6] = &desc_t1; dst1.src[7] = &uid_s1;

    ggml_cuda_kv_tier_prepare_qsa(ctx, &dst0);
    ggml_cuda_kv_tier_prepare_qsa(ctx, &dst1);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
    ggml_backend_cuda_kv_tier_unbind_scores(&t_scores);

    std::vector<uint16_t> h_imp(e->total_units, 0u);
    CUDA_CHECK(cudaMemcpy(h_imp.data(), e->map.unit_imp, e->total_units * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    const uint32_t copy_n = std::min<uint32_t>(n_units_each, n_pool_each);
    for (uint32_t i = 0; i < copy_n; ++i) {
        const uint32_t g   = i / P;
        const uint32_t sub = i % P;
        out_seq0_imp[i] = h_imp[size_t(seq0_rec_table[g]) * P + sub];
        out_seq1_imp[i] = h_imp[size_t(seq1_rec_table[g]) * P + sub];
    }

    CUDA_CHECK(cudaFree(d_mask));
    CUDA_CHECK(cudaFree(d_uid));
    CUDA_CHECK(cudaFree(d_desc1));
    CUDA_CHECK(cudaFree(d_desc0));
    CUDA_CHECK(cudaFree(d_pidxs));
    CUDA_CHECK(cudaFree(d_scores));
    return true;
}

// R8-M3 + R9-M3: Direct device-VMM record read helper (bypasses host_cpu!) to independently prove Stage 2 H2D mirroring.
// Validates exact buffer ownership, repacked Stage 2 state, and physical VMM page coverage before reading device memory!
bool ggml_backend_cuda_kv_tier_test_read_vmm_record(
        ggml_backend_buffer_t buf, const ggml_tensor * tensor,
        uint32_t record_id, void * out_bytes, size_t size) {
    if (!buf || !tensor || !out_bytes || size == 0 || !ggml_cuda_kv_tier_is_buft(buf->buft)) {
        return false;
    }
    auto * b = static_cast<kv_tier_buffer *>(buf->context);
    if (kv_tier_buf_from_tensor(tensor) != b ||
        b->stage != GGML_KV_TIER_STAGE2_CUTOVER || b->in_place_codec || !b->vmm) {
        return false;
    }
    auto * e = kv_tier_entry(tensor);
    if (!e || !e->vmm_ptr || record_id >= e->records) {
        return false;
    }
    const size_t stride = b->type->spec.record_stride;
    if (size > stride) {
        return false;
    }
    const size_t mapped_pages = ggml_cuda_elastic_mapped_prefix(b->vmm, e->vmm_off, e->nbytes);
    const size_t mapped_bytes = mapped_pages * b->vmm_page;
    const size_t rec_off      = size_t(record_id) * stride;
    if (rec_off > mapped_bytes || size > mapped_bytes - rec_off) {
        return false;
    }
    ggml_cuda_set_device(b->device);
    if (b->copy_stream != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(b->copy_stream));
    }
    CUDA_CHECK(cudaMemcpy(out_bytes, e->vmm_ptr + rec_off, size, cudaMemcpyDeviceToHost));
    return true;
}

// ============================================================================
// Look-Ahead Predictive KV Fetch-Ahead API (GGML_OP_LSA_PREFETCH on kv-tier)
// ============================================================================

template <typename T>
static void kv_tier_j3_reserve_buf(T *& ptr, size_t & cap, bool & owned, size_t need) {
    if (need <= cap) {
        return;
    }
    if (ptr != nullptr && owned) {
        CUDA_CHECK(cudaFree(ptr));
    }
    ptr   = nullptr;
    owned = false;
    cap = align_up(need, 4096u);
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&ptr), cap * sizeof(T)));
    owned = true;
    g_kv_tier_pf_gen.fetch_add(1ULL, std::memory_order_acq_rel);
}

static uint32_t kv_tier_pf_max_strips() {
    static const uint32_t lim = [] {
        const char * v = std::getenv("LLAMA_LSA_J3_MAX_STRIPS");
        if (v && *v) {
            const int n = std::atoi(v);
            if (n >= 1 && n <= int(KV_TIER_PF_STAGE_MAX_CAP)) {
                return uint32_t(n);
            }
        }
        return 64u;
    }();
    return lim;
}

static uint32_t kv_tier_pf_copy_blocks() {
    static const uint32_t blocks = [] {
        const char * v = std::getenv("GGML_CUDA_LSA_J3_COPY_BLOCKS");
        if (v && *v) {
            const int n = std::atoi(v);
            if (n >= 1 && n <= 256) {
                return uint32_t(n);
            }
        }
        return 8u;
    }();
    return blocks;
}

bool ggml_cuda_kv_tier_lsa_prefetch_graphs_ok() {
    return g_kv_tier_active_buffers.load(std::memory_order_acquire) > 0u;
}

uint64_t ggml_cuda_kv_tier_lsa_prefetch_generation() {
    return g_kv_tier_pf_gen.load(std::memory_order_acquire);
}

void ggml_cuda_kv_tier_lsa_prefetch_reserve(const ggml_tensor * dst) {
    if (!dst || dst->op != GGML_OP_LSA_PREFETCH || !dst->src[0] || !dst->src[1]) {
        return;
    }
    auto * e = kv_tier_entry(dst->src[1]);
    auto * b = kv_tier_buf_from_tensor(dst->src[1]);
    if (!e || !b || b->stage != GGML_KV_TIER_STAGE3_HYBRID || !e->use_device_map || !e->device_map) {
        return;
    }
    if (e->map.base.cells != GGML_LSA_STRIP_CELLS && e->map.base.cells != GGML_LSA_PAGE_CELLS) {
        return;
    }
    const int src = ggml_get_op_params_i32(dst, 2);
    if (src < 0 || src >= GGML_LSA_PREFETCH_SOURCES) {
        return;
    }
    const ggml_tensor * desc  = dst->src[0];
    const ggml_tensor * units = dst->src[2];
    const int flags = ggml_get_op_params_i32(dst, 1);
    if (!units && !(flags & GGML_LSA_PREFETCH_PREV)) {
        return;
    }
    ggml_cuda_set_device(b->device);
    std::lock_guard<std::mutex> plock(b->pf_mtx);
    kv_tier_j3_reserve_buf(e->j3_desc[src], e->j3_desc_cap[src], e->j3_desc_owned[src], size_t(ggml_nelements(desc)));
    if (units != nullptr) {
        kv_tier_j3_reserve_buf(e->j3_units[src], e->j3_units_cap[src], e->j3_units_owned[src], size_t(ggml_nelements(units)));
    }
}

void ggml_cuda_kv_tier_lsa_prefetch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!dst) {
        return;
    }
    CUDA_CHECK(cudaMemsetAsync(dst->data, 0, sizeof(float), ctx.stream()));
    const ggml_tensor * desc  = dst->src[0];
    const ggml_tensor * body  = dst->src[1];
    const ggml_tensor * units = dst->src[2];
    if (!desc || !body) {
        return;
    }
    auto * e = kv_tier_entry(body);
    auto * b = kv_tier_buf_from_tensor(body);
    if (!e || !b || e->device != ctx.device ||
        b->stage != GGML_KV_TIER_STAGE3_HYBRID || !e->use_device_map || !e->device_map ||
        !b->pf_stream || !b->pf_fork_ev || !e->pf_done_ev) {
        return; // Stage 1 / Stage 2: immediate zero-cost no-op
    }
    if (e->map.base.cells != GGML_LSA_STRIP_CELLS && e->map.base.cells != GGML_LSA_PAGE_CELLS) {
        return;
    }
    const int pred_unit_cells = ggml_get_op_params_i32(dst, 0);
    const int flags           = ggml_get_op_params_i32(dst, 1);
    const int src             = ggml_get_op_params_i32(dst, 2);
    const int target_ku       = ggml_get_op_params_i32(dst, 3);
    const uint32_t xl_k       = uint32_t(std::max(0, std::min(ggml_get_op_params_i32(dst, 4), int(KV_TIER_PF_STAGE_MAX_CAP))));
    const uint32_t xl_safety  = uint32_t(std::max(0, ggml_get_op_params_i32(dst, 5)));
    const float    xl_margin  = ggml_get_op_params_f32(dst, 6);
    GGML_ASSERT(src >= 0 && src < GGML_LSA_PREFETCH_SOURCES);
    GGML_ASSERT(desc->type == GGML_TYPE_I32 && ggml_is_contiguous(desc));
    GGML_ASSERT(!units || (units->type == GGML_TYPE_F32 && ggml_is_contiguous(units) && pred_unit_cells >= 1));
    const bool use_prev     = (flags & GGML_LSA_PREFETCH_PREV) != 0;
    const bool protect_prev = (flags & GGML_LSA_PREFETCH_PROTECT_PREV) != 0;
    if (!units && !use_prev) {
        return;
    }

    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap));
    const bool capturing = (cap != cudaStreamCaptureStatusNone);

    const size_t ndesc      = size_t(ggml_nelements(desc));
    const size_t nunits_tot = units ? size_t(ggml_nelements(units)) : 0u;
    const bool   use_stage  = (e->map.base.stage != nullptr && e->map.base.stage_n >= 2u);
    if (xl_k > 0u && !use_stage) {
        return; // a cross-layer guess may never evict a hot slot
    }

    std::lock_guard<std::mutex> plock(b->pf_mtx);
    if (e->j3_issued[src]) {
        kv_tier_pf_join_locked(ctx.stream(), e, &ctx);
    }
    if (capturing) {
        if ((units != nullptr || !use_stage) && ndesc > e->j3_desc_cap[src]) {
            return;
        }
        if (units && nunits_tot > e->j3_units_cap[src]) {
            return; // reserve() should have sized these before capture; skip safely if undersized
        }
    } else {
        if (units != nullptr || !use_stage) {
            kv_tier_j3_reserve_buf(e->j3_desc[src], e->j3_desc_cap[src], e->j3_desc_owned[src], ndesc);
        }
        if (units != nullptr) {
            kv_tier_j3_reserve_buf(e->j3_units[src], e->j3_units_cap[src], e->j3_units_owned[src], nunits_tot);
        }
    }

    if (units != nullptr || !use_stage) {
        CUDA_CHECK(cudaMemcpyAsync(e->j3_desc[src], desc->data, ndesc * sizeof(int32_t),
                cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    int64_t nunits = 0;
    int     nrows  = 0;
    if (units != nullptr) {
        nunits = units->ne[0];
        nrows  = int(units->ne[1]);
        CUDA_CHECK(cudaMemcpyAsync(e->j3_units[src], units->data, ggml_nbytes(units),
                cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    e->j3_issued[src] = true;
    b->pf_ever_issued = true;

    cudaStream_t side = b->pf_stream;
    CUDA_CHECK(cudaEventRecord(b->pf_fork_ev, ctx.stream()));
    CUDA_CHECK(cudaStreamWaitEvent(side, b->pf_fork_ev, 0));

    const uint32_t max_pf = xl_k > 0u ? xl_k : kv_tier_pf_max_strips();
    const uint32_t cp_blks = std::max<uint32_t>(1u, std::min(kv_tier_pf_copy_blocks(), max_pf));
    if (use_stage) {
        // Zero-eviction stage-backed look-ahead prefetch: stages top-K cold misses directly into m.stage[0..k)
        // without touching or evicting a single hot 2-hit slot in m.card!
        kv_tier_j3_stage_select_kernel<<<1, 256, 0, side>>>(
                e->device_map,
                (units != nullptr) ? e->j3_desc[src] : nullptr,
                (units != nullptr) ? e->j3_units[src] : nullptr,
                nunits, nrows, pred_unit_cells,
                use_prev ? 1 : 0, target_ku, max_pf, 1, xl_k, xl_safety, xl_margin);
        kv_tier_copy_pf_stage_kernel<<<dim3(cp_blks, e->map.base.heads), 128, 0, side>>>(
                e->device_map);
    } else {
        // Fallback when staging is disabled (stage_n == 0): unified top-K selector strictly capped to max_pf.
        kv_tier_j3_stage_select_kernel<<<1, 256, 0, side>>>(
                e->device_map,
                (units != nullptr) ? e->j3_desc[src] : nullptr,
                (units != nullptr) ? e->j3_units[src] : nullptr,
                nunits, nrows, pred_unit_cells,
                0, target_ku, max_pf, 0, 0u, 0u, 0.0f);
        kv_tier_j3_assign_kernel<<<1, 256, 0, side>>>(e->device_map, protect_prev ? 1 : 0, max_pf);
        kv_tier_copy_assigned_kernel<<<dim3(cp_blks, e->map.base.heads), 128, 0, side>>>(e->device_map);
    }
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(e->pf_done_ev, side));
    e->pf_pending   = true;
    e->pf_owner_ctx = &ctx;
}

void ggml_cuda_kv_tier_lsa_prefetch_graph_end(ggml_backend_cuda_context & ctx) {
    if (g_kv_tier_active_buffers.load(std::memory_order_acquire) == 0u) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_kv_tier_buffers_mutex);
    for (auto * b : g_kv_tier_buffers) {
        if (!b || b->device != ctx.device) {
            continue;
        }
        std::lock_guard<std::mutex> plock(b->pf_mtx);
        for (auto & t : b->tensors) {
            kv_tier_pf_join_locked(ctx.stream(), t.get(), &ctx);
        }
    }
}

bool ggml_backend_cuda_kv_tier_test_lsa_prefetch(
        ggml_backend_buffer_t buf, const ggml_tensor * tensor,
        const int32_t * prev_unit_ids, uint32_t n_prev_units,
        const float * pred_units_host, uint32_t n_pred_units, int pred_unit_cells,
        int flags,
        const int32_t * verify_unit_ids, uint32_t n_verify_units,
        int32_t * out_table_after_pf, int32_t * out_table_after_own,
        ggml_kv_tier_stats * out_stats) {
    if (!buf || !tensor || !ggml_cuda_kv_tier_is_buft(buf->buft)) {
        return false;
    }
    auto * b = static_cast<kv_tier_buffer *>(buf->context);
    auto * e = kv_tier_entry(tensor);
    if (!e || !e->use_device_map || !e->device_map || b->stage != GGML_KV_TIER_STAGE3_HYBRID) {
        return false;
    }
    ggml_cuda_set_device(b->device);
    ggml_backend_cuda_context ctx(b->device);

    // 1. Optional initial own resolve so the staged list and slot stamps are populated (for PROTECT_PREV / PREV).
    if (prev_unit_ids != nullptr && n_prev_units > 0) {
        int32_t * d_prev = nullptr;
        CUDA_CHECK(cudaMalloc(&d_prev, n_prev_units * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpyAsync(d_prev, prev_unit_ids, n_prev_units * sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream()));
        if (e->map.base.stage_n > 0) {
            kv_tier_stage_reset_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
            ++e->reset_launched;
        }
        kv_tier_begin_epoch_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
        const uint32_t nb = std::max<uint32_t>(1u, (n_prev_units + 255u) / 256u);
        kv_tier_mark_units_body_kernel<<<nb, 256, 0, ctx.stream()>>>(e->device_map, d_prev, nullptr, n_prev_units);
        kv_tier_assign_clock_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
        ++e->assign_launched;
        kv_tier_launch_probation_save(ctx.stream(), e, /*from_stage=*/false);
        kv_tier_copy_assigned_kernel<<<dim3(32, e->map.base.heads), 128, 0, ctx.stream()>>>(e->device_map);
        kv_tier_copy_staged_kernel<<<dim3(32, e->map.base.heads), 128, 0, ctx.stream()>>>(e->device_map);
        kv_tier_launch_probation_save(ctx.stream(), e, /*from_stage=*/true);
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        CUDA_CHECK(cudaFree(d_prev));
    }

    // 2. Build descriptor + optional prediction tensor and fire real ggml_cuda_kv_tier_lsa_prefetch!
    std::vector<int32_t> h_desc(GGML_SJKVARN_DESC_N_ENTRIES, 0);
    h_desc[GGML_SJKVARN_DESC_S]     = 0;
    h_desc[GGML_SJKVARN_DESC_B]     = int32_t(e->records * e->map.base.group);
    h_desc[GGML_SJKVARN_DESC_B_OLD] = int32_t(e->records * e->map.base.group);
    h_desc[GGML_SJKVARN_DESC_N]     = int32_t(e->records * e->map.base.group);
    h_desc[GGML_SJKVARN_DESC_G]     = int32_t(e->map.base.group);
    h_desc[GGML_SJKVARN_DESC_TABLE] = 0;

    int32_t * d_desc  = nullptr;
    float   * d_units = nullptr;
    float   * d_out   = nullptr;
    CUDA_CHECK(cudaMalloc(&d_desc, h_desc.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_desc, h_desc.data(), h_desc.size() * sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream()));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(float)));
    if (pred_units_host != nullptr && n_pred_units > 0) {
        CUDA_CHECK(cudaMalloc(&d_units, n_pred_units * sizeof(float)));
        CUDA_CHECK(cudaMemcpyAsync(d_units, pred_units_host, n_pred_units * sizeof(float), cudaMemcpyHostToDevice, ctx.stream()));
    }

    ggml_tensor t_desc{};
    t_desc.type = GGML_TYPE_I32; t_desc.ne[0] = int64_t(h_desc.size()); t_desc.ne[1] = 1; t_desc.ne[2] = 1; t_desc.ne[3] = 1;
    t_desc.nb[0] = sizeof(int32_t); t_desc.nb[1] = t_desc.ne[0] * sizeof(int32_t);
    t_desc.nb[2] = t_desc.nb[1]; t_desc.nb[3] = t_desc.nb[1];
    t_desc.data = d_desc;

    ggml_tensor t_units{};
    if (d_units != nullptr) {
        t_units.type = GGML_TYPE_F32; t_units.ne[0] = n_pred_units; t_units.ne[1] = 1; t_units.ne[2] = 1; t_units.ne[3] = 1;
        t_units.nb[0] = sizeof(float); t_units.nb[1] = size_t(n_pred_units) * sizeof(float);
        t_units.nb[2] = t_units.nb[1]; t_units.nb[3] = t_units.nb[1];
        t_units.data = d_units;
    }

    ggml_tensor dst{};
    dst.op = GGML_OP_LSA_PREFETCH;
    dst.type = GGML_TYPE_F32; dst.ne[0] = 1; dst.ne[1] = 1; dst.ne[2] = 1; dst.ne[3] = 1;
    dst.data = d_out;
    dst.src[0] = &t_desc;
    dst.src[1] = const_cast<ggml_tensor *>(tensor);
    dst.src[2] = d_units ? &t_units : nullptr;
    ggml_set_op_params_i32(&dst, 0, pred_unit_cells);
    ggml_set_op_params_i32(&dst, 1, flags);
    ggml_set_op_params_i32(&dst, 2, 0);

    ggml_cuda_kv_tier_lsa_prefetch_reserve(&dst);
    ggml_cuda_kv_tier_lsa_prefetch(ctx, &dst);
    ggml_cuda_kv_tier_join(ctx, tensor);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));

    if (out_table_after_pf != nullptr && verify_unit_ids != nullptr && n_verify_units > 0) {
        for (uint32_t i = 0; i < n_verify_units; ++i) {
            int32_t ent = -1;
            CUDA_CHECK(cudaMemcpy(&ent, e->map.base.table + verify_unit_ids[i], sizeof(int32_t), cudaMemcpyDeviceToHost));
            out_table_after_pf[i] = ent;
        }
    }

    // 3. Run target layer's own resolve on verify_unit_ids so pf_hits increments for every prefetched unit!
    if (verify_unit_ids != nullptr && n_verify_units > 0) {
        int32_t * d_ver = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ver, n_verify_units * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpyAsync(d_ver, verify_unit_ids, n_verify_units * sizeof(int32_t), cudaMemcpyHostToDevice, ctx.stream()));
        if (e->map.base.stage_n > 0) {
            kv_tier_stage_reset_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
            ++e->reset_launched;
        }
        kv_tier_begin_epoch_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
        const uint32_t nb = std::max<uint32_t>(1u, (n_verify_units + 255u) / 256u);
        kv_tier_mark_units_body_kernel<<<nb, 256, 0, ctx.stream()>>>(e->device_map, d_ver, nullptr, n_verify_units);
        kv_tier_assign_clock_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
        ++e->assign_launched;
        kv_tier_launch_probation_save(ctx.stream(), e, /*from_stage=*/false);
        kv_tier_copy_assigned_kernel<<<dim3(32, e->map.base.heads), 128, 0, ctx.stream()>>>(e->device_map);
        kv_tier_copy_staged_kernel<<<dim3(32, e->map.base.heads), 128, 0, ctx.stream()>>>(e->device_map);
        kv_tier_launch_probation_save(ctx.stream(), e, /*from_stage=*/true);
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        if (out_table_after_own != nullptr) {
            for (uint32_t i = 0; i < n_verify_units; ++i) {
                int32_t ent = -1;
                CUDA_CHECK(cudaMemcpy(&ent, e->map.base.table + verify_unit_ids[i], sizeof(int32_t), cudaMemcpyDeviceToHost));
                out_table_after_own[i] = ent;
            }
        }
        CUDA_CHECK(cudaFree(d_ver));
    }

    if (out_stats != nullptr) {
        ggml_backend_cuda_kv_tier_get_stats(buf, out_stats);
    }

    if (d_units) { CUDA_CHECK(cudaFree(d_units)); }
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_desc));
    return true;
}

#else // !GGML_USE_VMM || GGML_USE_HIP || GGML_USE_MUSA (R3-B1: clean HIP/MUSA/no-VMM compilation stubs)

bool ggml_backend_cuda_kv_tier_vmm_available(ggml_backend_dev_t) { return false; }
void ggml_backend_cuda_kv_tier_first_ranges(const size_t *, const size_t *, int) {}
ggml_backend_buffer_type_t ggml_backend_cuda_kv_tier_buffer_type(ggml_backend_dev_t, const ggml_kv_tier_spec *) { return nullptr; }
bool ggml_cuda_kv_tier_is_buft(ggml_backend_buffer_type_t) { return false; }
bool ggml_cuda_kv_tier_buft_is_tiered(ggml_backend_buffer_type_t) { return false; }
bool ggml_cuda_kv_tier_is_tensor(const ggml_tensor *) { return false; }
int ggml_cuda_kv_tier_direct_device(const ggml_tensor * body) {
    while (body != nullptr && body->view_src) {
        body = body->view_src;
    }
    return body != nullptr && body->buffer != nullptr ? ggml_cuda_q8p_buffer_device(body->buffer) : -1;
}
bool ggml_cuda_kv_tier_is_active_strip(const ggml_tensor *) { return false; }
const char * ggml_cuda_kv_tier_body(const ggml_tensor * body) { return body ? static_cast<const char *>(body->data) : nullptr; }
uint8_t * ggml_cuda_kv_tier_seal_output(const ggml_tensor * dst) { return dst ? static_cast<uint8_t *>(dst->data) : nullptr; }
const int32_t * ggml_cuda_kv_tier_table(const ggml_tensor *, uint32_t *) { return nullptr; }
uint64_t ggml_cuda_kv_tier_generation() { return 0ULL; }
bool ggml_cuda_kv_tier_graph_matches(const void *, const void *, bool) { return true; }
bool ggml_cuda_kv_tier_bypass_graph(int, const ggml_cgraph *) { return false; }
void ggml_cuda_kv_tier_prepare_qsa(ggml_backend_cuda_context &, const ggml_tensor *) {}
void ggml_cuda_kv_tier_prepare_page(ggml_backend_cuda_context &, const ggml_tensor *) {}
void ggml_cuda_kv_tier_prepare_strip(ggml_backend_cuda_context &, const ggml_tensor *, const int32_t *, const int32_t *) {}
void ggml_cuda_kv_tier_prepare_strip_multi(ggml_backend_cuda_context &, const ggml_tensor *, const int32_t *, const int32_t *, int, int) {}
void ggml_cuda_kv_tier_join(ggml_backend_cuda_context &, const ggml_tensor *) {}
void ggml_cuda_kv_tier_refresh(ggml_backend_cuda_context &, const ggml_tensor *) {}
void ggml_cuda_kv_tier_page_ahead(ggml_backend_cuda_context &, const ggml_tensor *) {}
void ggml_cuda_kv_tier_graph_begin(ggml_backend_cuda_context &) {}
bool ggml_cuda_kv_tier_strips_of(const ggml_backend_cuda_context &, const ggml_tensor *, int, ggml_cuda_kv_tier_strips *) { return false; }
bool ggml_cuda_kv_tier_prompt_strips() { return false; }
void ggml_cuda_kv_tier_capture_commit(ggml_backend_cuda_context &, const void *, size_t) {}
void ggml_cuda_kv_tier_on_graph_launch(ggml_backend_cuda_context &, const void *, size_t) {}
void ggml_cuda_kv_tier_on_graph_trim(const void *, size_t) {}
void ggml_cuda_kv_tier_on_ctx_destroy(const ggml_backend_cuda_context *) {}
bool ggml_cuda_kv_tier_ahead_cut_at(const ggml_cgraph *, int) { return false; }
void ggml_cuda_kv_tier_ahead_replay_cut(ggml_backend_cuda_context &, const ggml_cgraph *, const int *, int, int) {}
bool ggml_cuda_kv_tier_lsa_prefetch_graphs_ok() { return false; }
uint64_t ggml_cuda_kv_tier_lsa_prefetch_generation() { return 0ULL; }
void ggml_cuda_kv_tier_lsa_prefetch_reserve(const ggml_tensor *) {}
void ggml_cuda_kv_tier_lsa_prefetch(ggml_backend_cuda_context &, ggml_tensor *) {}
void ggml_cuda_kv_tier_lsa_prefetch_graph_end(ggml_backend_cuda_context &) {}
void ggml_backend_cuda_kv_tier_bind_scores(const ggml_tensor *, const ggml_tensor *, uint32_t, uint32_t, bool) {}
void ggml_backend_cuda_kv_tier_bind_qsa_scores(const ggml_tensor *, const ggml_tensor *, uint32_t, uint32_t, bool, const ggml_tensor *, const ggml_tensor *, int, uint32_t) {}
void ggml_backend_cuda_kv_tier_unbind_scores(const ggml_tensor *) {}
bool ggml_cuda_kv_tier_has_score(const ggml_tensor *) { return false; }
void ggml_cuda_kv_tier_ingest_scores(ggml_backend_cuda_context &, const ggml_tensor *) {}
bool ggml_backend_cuda_kv_tier_get_stats(ggml_backend_buffer_t, ggml_kv_tier_stats *) { return false; }
bool ggml_backend_cuda_kv_tier_set_hard_reserve(ggml_backend_buffer_t, size_t) { return false; }
bool ggml_backend_cuda_kv_tier_ensure_meta(ggml_backend_buffer_t, uint32_t) { return false; }
bool ggml_backend_cuda_kv_tier_estimate_bytes(ggml_backend_buffer_t, uint32_t, uint32_t, uint32_t, ggml_kv_tier_budget_est *) { return false; }
bool ggml_backend_cuda_kv_tier_map_groups(ggml_backend_buffer_t, uint32_t, ggml_backend_t) { return false; }
bool ggml_backend_cuda_kv_tier_extend_stage2_vmm(ggml_backend_buffer_t, uint32_t, ggml_backend_t) { return false; }
bool ggml_backend_cuda_kv_tier_begin_cutover(ggml_backend_buffer_t, const ggml_kv_tier_cutover_params *) { return false; }
bool ggml_backend_cuda_kv_tier_step_cutover(ggml_backend_buffer_t, size_t, uint32_t, bool, ggml_backend_t) { return false; }
bool ggml_backend_cuda_kv_tier_update_policy(ggml_backend_buffer_t, uint32_t, bool, uint32_t) { return false; }
bool ggml_backend_cuda_kv_tier_shrink_slots(ggml_backend_buffer_t, uint32_t, ggml_backend_t) { return false; }
bool ggml_backend_cuda_kv_tier_reset_to_stage1(ggml_backend_buffer_t, uint32_t, ggml_backend_t) { return false; }
bool ggml_backend_cuda_kv_tier_test_resolve(ggml_backend_buffer_t, const ggml_tensor *, const int32_t *, const float *, uint32_t, int32_t *, void *, size_t) { return false; }
bool ggml_backend_cuda_kv_tier_test_capture_replay(ggml_backend_buffer_t, const ggml_tensor *, const int32_t *, uint32_t, uint32_t, bool, uint32_t, int32_t *, int32_t *) { return false; }
bool ggml_backend_cuda_kv_tier_test_seal_refresh(ggml_backend_buffer_t, const ggml_tensor *, uint32_t, const void *) { return false; }
bool ggml_backend_cuda_kv_tier_test_async_stage(ggml_backend_buffer_t, const ggml_tensor *, const int32_t *, uint32_t, int32_t *, void *, size_t) { return false; }
bool ggml_backend_cuda_kv_tier_test_paged_scores(ggml_backend_buffer_t, const ggml_tensor *, const int32_t *, uint32_t, const float *, uint32_t, uint32_t, uint32_t, uint16_t *, uint32_t) { return false; }
bool ggml_backend_cuda_kv_tier_test_two_ctx_join(ggml_backend_buffer_t, const ggml_tensor *, const int32_t *, uint32_t, int32_t *, void *, size_t) { return false; }
bool ggml_backend_cuda_kv_tier_test_ahead_reseal(ggml_backend_buffer_t, const ggml_tensor *, const ggml_tensor *, uint32_t, const void *, const void *, int32_t *, void *, size_t) { return false; }
bool ggml_backend_cuda_kv_tier_test_async_ahead_order(ggml_backend_buffer_t, const ggml_tensor *, const ggml_tensor *, uint32_t, uint32_t, uint32_t) { return false; }
bool ggml_backend_cuda_kv_tier_test_graph_handshake(ggml_backend_buffer_t, const ggml_tensor *, const ggml_tensor *, uint32_t) { return false; }
bool ggml_backend_cuda_kv_tier_test_qsa_prepare(ggml_backend_buffer_t, const ggml_tensor *, bool, const int32_t *, uint32_t, uint32_t *, int32_t *, void *, size_t) { return false; }
bool ggml_backend_cuda_kv_tier_test_qsa_multi_stream_scores(ggml_backend_buffer_t, const ggml_tensor *, const int32_t *, const int32_t *, uint32_t, uint32_t, uint16_t *, uint16_t *, uint32_t) { return false; }
bool ggml_backend_cuda_kv_tier_test_read_vmm_record(ggml_backend_buffer_t, const ggml_tensor *, uint32_t, void *, size_t) { return false; }
bool ggml_backend_cuda_kv_tier_test_lsa_prefetch(ggml_backend_buffer_t, const ggml_tensor *, const int32_t *, uint32_t, const float *, uint32_t, int, int, const int32_t *, uint32_t, int32_t *, int32_t *, ggml_kv_tier_stats *) { return false; }

#endif
