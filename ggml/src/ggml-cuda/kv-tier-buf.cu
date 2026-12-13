#include "kv-tier-buf.cuh"
#include "elastic-buf.cuh"
#include "ggml-backend-impl.h"
#include "../ggml-sjkvarn.h"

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
#    include <sys/mman.h>
#endif

// Implemented in fattn-sjkvarn-compact.cu (same check as qsa-resident-clock.cu:1549).
bool ggml_cuda_flash_attn_ext_sj_kvarn_compact_direct_sel_skip_rows_mask(
        ggml_backend_cuda_context & ctx, const ggml_tensor * dst);

namespace {

constexpr int    KV_TIER_CTL_WORDS       = 16; // 0 epoch, 1 hand, 2 n_miss, 3 active(QSA), 4 assigned, 5 filled_slots, 6..15 counters
constexpr int    KV_TIER_STAGE_CTL_WORDS = 8;  // 0 staged_this_resolve, 2..3 u64 staged_total, 4..5 u64 overflow_total
constexpr size_t KV_TIER_HOST_CHUNK      = size_t(64) << 20; // 64 MiB chunked pinned host allocation
constexpr size_t KV_TIER_DEFAULT_PAGE    = size_t(2)  << 20; // 2 MiB VMM granularity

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
    // Host-side Stage 2 evacuation bookkeeping
    std::vector<uint8_t>   host_valid;          // [records] 1 once host_cpu holds authoritative record bytes
    std::vector<uint8_t>   vmm_table_live;      // [records] 1 while in-place device m.table[r] still points into tail VMM
    std::vector<uint8_t>   in_evac_queue;       // [records] 1 while r is queued at or ahead of evac_cursor
    std::vector<uint32_t>  evac_order;          // record indices remaining to copy D2H
    size_t                 evac_cursor      = 0;
    uint32_t               evac_target      = 0; // high-water record count scheduled for D2H
    // R3-H4: Persistent device-owned logical unit scores inside meta_pool (zero retained GGML score pointer!).
    uint16_t             * logical_unit_imp = nullptr; // [total_units] populated synchronously inside ingest_scores()
    bool                   has_logical_scores = false;
    // R3-M4: Copy-engine DMA stage-ahead state for double-buffered 128-cell low-bit staging.
    int32_t              * ahead_mirror     = nullptr; // pinned host mirror [stage_n + 1]
    int32_t              * ahead_applied    = nullptr; // device list [stage_n + 1] inside meta_pool
    cudaEvent_t            mirror_done      = nullptr;
    bool                   mirror_valid     = false;
};

struct kv_tier_buffer {
    int                    device               = 0;
    int                    physical             = 0;
    kv_tier_type         * type                 = nullptr;
    ggml_cuda_elastic    * vmm                  = nullptr;
    void                 * vmm_base             = nullptr;
    size_t                 vmm_size             = 0;
    size_t                 vmm_page             = KV_TIER_DEFAULT_PAGE;
    size_t                 hard_reserve_bytes   = 0; // R3-H2: backend-enforced hard VRAM cap floor
    uint8_t                clear_val            = 0;
    uint32_t               stage                = GGML_KV_TIER_STAGE1_FULL_VRAM;
    uint32_t               stage1_mapped_groups = 0;
    uint32_t               stage_units          = 0;
    uint32_t               target_hot_units     = 0;
    bool                   use_device_map       = false;
    bool                   in_place_codec       = false;

    // Lazy Stage 2/3 pinned host master (0 bytes in Stage 1)
    char                 * host_cpu             = nullptr;
    const char           * host_dev             = nullptr;
    size_t                 host_bytes           = 0;
    bool                   chunked_pin          = false;
    std::vector<std::pair<char *, size_t>> host_chunks;

    // Lazy Stage 2/3 single coalesced GPU metadata pool + shared staging buffer (0 bytes in Stage 1)
    char                 * meta_pool            = nullptr;
    size_t                 meta_pool_bytes      = 0;
    char                 * stage_buf            = nullptr;
    char                 * stage_buf2           = nullptr;
    size_t                 stage_buf_bytes      = 0;

    // Low-priority non-blocking D2H evacuation stream & event-ordered async staging stream (created lazily at Stage 2)
    cudaStream_t           copy_stream          = nullptr;
    cudaStream_t           stage_stream         = nullptr;
    cudaEvent_t            prep_ready_ev        = nullptr;
    cudaEvent_t            stage_done_ev        = nullptr;
    bool                   stage_pending        = false;
    int32_t                ahead_layer          = -1; // layer index whose stage_buf holds DMA-prefetched records

    size_t                 evac_done_bytes      = 0;
    size_t                 evac_total_bytes     = 0;

    std::vector<std::unique_ptr<kv_tier_tensor>> tensors;
};

static std::mutex g_kv_tier_buffers_mutex;
static std::vector<kv_tier_buffer *> g_kv_tier_buffers;

struct kv_tier_score_binding {
    const ggml_tensor * body             = nullptr;
    uint32_t            score_unit_cells = 16;
    uint32_t            sink_cells       = 0;
    bool                paged            = false;
};

static std::atomic<uint64_t> g_kv_tier_gen{0};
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
    if (head == 0 && threadIdx.x == 0 && tm.evac_valid != nullptr) {
        tm.evac_valid[record] = 1u;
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
    }
    if (blockIdx.x == 0 && threadIdx.x == 0 && new_slots > 0) {
        if (m.ctl[1] >= new_slots) {
            m.ctl[1] %= new_slots;
        }
        if (m.ctl[5] > new_slots) {
            m.ctl[5] = new_slots;
        }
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
        return;
    }
    const float clamped = fminf(fmaxf(mx * 0.25f, -12.0f), 12.0f);
    const float sig     = 1.0f / (1.0f + expf(-clamped));
    const uint16_t q    = uint16_t(fminf(65535.0f, fmaxf(1.0f, sig * 65535.0f)));
    unit_imp[phys_unit] = q;
}

// R3-H4: Scatter persistent logical unit scores (reduced synchronously inside ingest_scores()) into physical
// unit_imp[] inside prepare_* using the scheduler-managed device-local descriptor!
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
        const uint16_t v = logical_unit_imp[idx];
        if (v > 0u) {
            unit_imp[idx] = v;
        }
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
        const uint16_t v = logical_unit_imp[idx];
        if (v > 0u) {
            unit_imp[phys_unit] = v;
        }
    }
}

// R3-M4: Install DMA-prefetched stage records [0..k) into table[] BEFORE mark so hits bypass PCIe!
static __global__ void kv_tier_apply_ahead_kernel(
        const ggml_cuda_tiered_map * d_tm, const int32_t * ahead_applied) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const auto & m = tm.base;
    if (!ahead_applied || !m.stage_ctl || !m.stage_page || m.stage_n == 0) {
        return;
    }
    const uint32_t k = min(uint32_t(max(0, ahead_applied[0])), m.stage_n);
    const uint32_t total_units = m.records * (m.group / m.cells);
    for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < k; j += gridDim.x * blockDim.x) {
        const int r = ahead_applied[1 + j];
        m.stage_page[j] = r;
        if (r >= 0 && uint32_t(r) < total_units) {
            // Only claim cold entries (-1); never overwrite a hot VRAM slot (>= 0)!
            atomicCAS(m.table + r, -1, -3 - int(j));
        }
    }
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        m.stage_ctl[0] = k;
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
        const uint32_t k = atomicAdd(m.stage_ctl, 1u);
        if (k < m.stage_n) {
            m.stage_page[k] = unit;
            m.table[unit]   = -3 - int(k);
            atomicAdd(reinterpret_cast<unsigned long long *>(m.stage_ctl + 2), 1ULL);
            return;
        }
        atomicAdd(reinterpret_cast<unsigned long long *>(m.stage_ctl + 4), 1ULL);
    }
    m.table[unit] = -1; // fallback to pinned host master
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

// Common device mark helper: atomic imp16 EMA on hits, race-free 2-hit admission filter on misses.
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
            } else {
                kv_tier_route_to_stage(tm, u);
            }
        }
    }
}

// Reset stage entries from the previous resolve of this layer back to -1.
static __global__ void kv_tier_stage_reset_kernel(const ggml_cuda_tiered_map * d_tm) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const auto & m = tm.base;
    if (!m.stage_ctl || !m.stage_page || m.stage_n == 0) {
        return;
    }
    const uint32_t n = min(m.stage_ctl[0], m.stage_n);
    const uint32_t total_units = m.records * (m.group / m.cells);
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const int u = m.stage_page[i];
        if (u >= 0 && uint32_t(u) < total_units && m.table[u] == -3 - int(i)) {
            m.table[u] = -1;
        }
    }
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        m.stage_ctl[0] = 0;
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
    }
    __syncthreads();
    if (wrapped) {
        for (uint32_t s = threadIdx.x; s < m.slots; s += blockDim.x) {
            m.stamp[s] = 0u;
        }
        if (tm.seen_unit != nullptr) {
            const uint32_t total_units = m.records * (m.group / m.cells);
            for (uint32_t u = threadIdx.x; u < total_units; u += blockDim.x) {
                tm.seen_unit[u] = 0u;
            }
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
    const bool     use_admit   = (tm.admit_2hit != 0u) && (m.stage != nullptr) && (m.stage_n > 0u) &&
                                 (tm.seen_unit != nullptr) && (m.ctl[5] >= m.slots);
    const uint32_t admit_win   = max(2u, m.protect + 1u);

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

// Mark phase from LSA live-record list(s) (16-cell scalar 4/4 strips; supports both n_lists == 1 and per-head n_lists > 1).
static __global__ void kv_tier_mark_strip_lists_kernel(
        const ggml_cuda_tiered_map * d_tm, const int32_t * desc, const int32_t * lists, int n_lists, int list_stride) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const auto & m = tm.base;
    const uint32_t epoch     = m.ctl[0];
    const bool     use_admit = (tm.admit_2hit != 0u) && (m.stage != nullptr) && (m.stage_n > 0u) &&
                               (tm.seen_unit != nullptr) && (m.ctl[5] >= m.slots);
    const uint32_t admit_win = max(2u, m.protect + 1u);
    constexpr int  P         = 128 / GGML_LSA_STRIP_CELLS;

    for (int li = 0; li < n_lists; ++li) {
        const int32_t * list = lists + size_t(li) * size_t(list_stride);
        const int n_live = list[0];
        for (int o = threadIdx.x; o < n_live; o += blockDim.x) {
            const uint32_t e      = uint32_t(list[1 + o]);
            const int      g      = int(e & 0xFFFFFFu);
            const int      sm     = int(e >> 24);
            const int      record = desc[GGML_SJKVARN_DESC_TABLE] ? desc[GGML_SJKVARN_DESC_N_ENTRIES + g] : g;
            if (record < 0 || uint32_t(record) >= m.records) {
                continue;
            }
            for (int sl = 0; sl < P; ++sl) {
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
    const bool     use_admit = (tm.admit_2hit != 0u) && (m.stage != nullptr) && (m.stage_n > 0u) &&
                               (tm.seen_unit != nullptr) && (m.ctl[5] >= m.slots);
    const uint32_t admit_win = max(2u, m.protect + 1u);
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
    const bool     use_admit = (tm.admit_2hit != 0u) && (m.stage != nullptr) && (m.stage_n > 0u) &&
                               (tm.seen_unit != nullptr) && (m.ctl[5] >= m.slots);
    const uint32_t admit_win = max(2u, m.protect + 1u);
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

// Enhanced CLOCK eviction with K=4 lookahead lowest-imp16 victim selection.
// Block-uniform shared `keep_going` eliminates all divergent-barrier hazards (B6).
static __global__ void kv_tier_assign_clock_kernel(const ggml_cuda_tiered_map * d_tm) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const auto & m = tm.base;
    __shared__ uint32_t epoch, assigned, hand, nmiss, any_ok, keep_going;
    if (threadIdx.x == 0) {
        epoch      = m.ctl[0];
        assigned   = 0u;
        hand       = m.ctl[1];
        nmiss      = min(m.ctl[2], m.slots);
        any_ok     = 0u;
        keep_going = (nmiss > 0u && m.slots > 0u) ? 1u : 0u;
    }
    __syncthreads();
    if (keep_going == 0u) {
        if (threadIdx.x == 0) {
            m.ctl[4] = 0u;
            m.ctl[2] = 0u;
        }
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
                    } else {
                        atomicAdd(m.ctl + 5, 1u);
                    }
                    const int unit = m.miss_page[item];
                    m.tags[s]         = unit;
                    m.stamp[s]        = epoch;
                    m.ref[s]          = 1;
                    m.miss_slot[item] = int(s);
                    m.table[unit]     = int(s);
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
}

static __global__ void kv_tier_copy_assigned_kernel(const ggml_cuda_tiered_map * d_tm) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const uint32_t n_hot = tm.base.ctl[4];
    for (uint32_t i = blockIdx.x; i < n_hot; i += gridDim.x) {
        kv_tier_copy_unit_impl(tm, tm.base.miss_page[i], tm.base.card, tm.base.miss_slot[i], int(blockIdx.y));
    }
}

static __global__ void kv_tier_copy_staged_kernel(const ggml_cuda_tiered_map * d_tm, const int32_t * skip_ahead = nullptr) {
    const ggml_cuda_tiered_map tm = *d_tm;
    const auto & m = tm.base;
    if (!m.stage || !m.stage_ctl || !m.stage_page || m.stage_n == 0) {
        return;
    }
    const uint32_t n_st = min(m.stage_ctl[0], m.stage_n);
    const uint32_t start_idx = skip_ahead ? min(uint32_t(max(0, skip_ahead[0])), n_st) : 0u;
    for (uint32_t i = start_idx + blockIdx.x; i < n_st; i += gridDim.x) {
        kv_tier_copy_unit_impl(tm, m.stage_page[i], m.stage, int(i), int(blockIdx.y));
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

#if defined(__linux__)
    void * raw = mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw != MAP_FAILED) {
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
        munmap(raw, total_bytes);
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

// Carve one layer's GPU residency metadata from `base` (nullptr = compute size only). 256-byte aligned.
static size_t kv_tier_meta_layout(kv_tier_tensor * e, uint32_t slots, uint32_t stage_units,
        const ggml_kv_tier_spec & spec, char * base) {
    size_t off = 0;
    auto take = [&](size_t bytes) -> char * {
        char * p = (base && bytes > 0) ? (base + off) : nullptr;
        off += align_up(bytes, 256);
        return p;
    };
    const size_t total_units = e->total_units;
    char * meta       = take(size_t(e->records) * spec.heads_local * spec.meta_head_bytes);
    char * table      = take(total_units * sizeof(int32_t));
    char * tags       = take(size_t(slots) * sizeof(int32_t));
    char * stamp      = take(size_t(slots) * sizeof(uint32_t));
    char * ref        = take(size_t(slots) * sizeof(int32_t));
    char * imp16      = take(size_t(slots) * sizeof(uint32_t));
    char * unit_imp   = take(total_units * sizeof(uint16_t));
    char * log_imp    = take(total_units * sizeof(uint16_t));
    char * seen_unit  = take(total_units * sizeof(uint32_t));
    char * evac_valid = take(size_t(e->records) * sizeof(uint32_t));
    char * evac_dirty = take(size_t(e->records) * sizeof(uint32_t));
    char * evac_scr   = take(size_t(e->records) * sizeof(uint32_t));
    char * miss_page  = take(size_t(slots) * sizeof(int32_t));
    char * miss_slot  = take(size_t(slots) * sizeof(int32_t));
    char * ctl        = take(KV_TIER_CTL_WORDS * sizeof(uint32_t));
    char * stage_page = take(size_t(stage_units) * sizeof(int32_t));
    char * stage_ctl  = take(stage_units > 0 ? KV_TIER_STAGE_CTL_WORDS * sizeof(uint32_t) : 0);
    char * ahead_app  = take(stage_units > 0 ? size_t(stage_units + 1u) * sizeof(int32_t) : 0);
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
        e->logical_unit_imp = reinterpret_cast<uint16_t *>(log_imp);
        e->ahead_applied    = stage_units > 0 ? reinterpret_cast<int32_t *>(ahead_app) : nullptr;
        e->evac_rec_scratch = reinterpret_cast<uint32_t *>(evac_scr);
        e->device_map       = reinterpret_cast<ggml_cuda_tiered_map *>(dmap);
    }
    return off;
}

static void kv_tier_free_stage23_resources(kv_tier_buffer * b, bool preserve_head_pages = false) {
    ggml_cuda_set_device(b->device);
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
    if (b->prep_ready_ev != nullptr) {
        CUDA_CHECK(cudaEventDestroy(b->prep_ready_ev));
        b->prep_ready_ev = nullptr;
    }
    if (b->stage_done_ev != nullptr) {
        CUDA_CHECK(cudaEventDestroy(b->stage_done_ev));
        b->stage_done_ev = nullptr;
    }
    b->stage_pending = false;
    b->ahead_layer   = -1;
    if (b->stage_buf != nullptr) {
        CUDA_CHECK(cudaFree(b->stage_buf));
        b->stage_buf = nullptr;
    }
    if (b->stage_buf2 != nullptr) {
        CUDA_CHECK(cudaFree(b->stage_buf2));
        b->stage_buf2 = nullptr;
    }
    b->stage_buf_bytes = 0;
    if (b->meta_pool != nullptr) {
        CUDA_CHECK(cudaFree(b->meta_pool));
        b->meta_pool = nullptr;
    }
    b->meta_pool_bytes = 0;
    kv_tier_free_host_master(b);
    for (auto & e : b->tensors) {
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
        e->logical_unit_imp   = nullptr;
        e->has_logical_scores = false;
        e->ahead_applied      = nullptr;
        e->mirror_valid       = false;
        if (e->mirror_done != nullptr) {
            CUDA_CHECK(cudaEventDestroy(e->mirror_done));
            e->mirror_done = nullptr;
        }
        if (e->ahead_mirror != nullptr) {
            CUDA_CHECK(cudaFreeHost(e->ahead_mirror));
            e->ahead_mirror = nullptr;
        }
        if (!preserve_head_pages) {
            e->head_pages = 0;
        }
    }
    const bool had_stage23_graphs = b->use_device_map || (b->stage != GGML_KV_TIER_STAGE1_FULL_VRAM);
    if (b->use_device_map) {
        b->use_device_map = false;
        if (b->type) {
            b->type->active_tiered_buffers.fetch_sub(1u, std::memory_order_acq_rel);
        }
        g_kv_tier_active_buffers.fetch_sub(1u, std::memory_order_acq_rel);
    }
    // R2-B2: Always invalidate captured graphs when leaving Stage 2/3 (even repacked Stage 2 where
    // use_device_map was false, because captured seal graphs referenced device_map/evac_dirty!).
    if (had_stage23_graphs) {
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
            if (r < vmm_mapped_rec_cap) {
                CUDA_CHECK(cudaMemcpy(e->host_cpu + rec_lo, e->vmm_ptr + rec_lo, stride, cudaMemcpyDeviceToHost));
            } else {
                std::memset(e->host_cpu + rec_lo, b->clear_val, stride);
            }
        }
    }
}

static void kv_tier_buf_set_tensor(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    if (size == 0) {
        return;
    }
    auto * b = static_cast<kv_tier_buffer *>(buffer->context);
    auto * e = kv_tier_entry(tensor);
    ggml_cuda_set_device(b->device);
    if (b->copy_stream != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(b->copy_stream));
    }
    if (b->stage_stream != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(b->stage_stream));
        b->stage_pending = false;
        b->ahead_layer   = -1;
    }
    if (e) {
        e->mirror_valid = false;
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    const uintptr_t tensor_off = e ? size_t(reinterpret_cast<uintptr_t>(tensor->data) - reinterpret_cast<uintptr_t>(e->vmm_ptr)) : 0;
    const size_t abs_off = tensor_off + offset;

    if (b->stage == GGML_KV_TIER_STAGE1_FULL_VRAM || !e || !e->host_cpu) {
        if (b->vmm && e) {
            const uint32_t need_g = std::min<uint32_t>(e->records,
                    uint32_t((abs_off + size + b->type->spec.record_stride - 1) / b->type->spec.record_stride));
            const uint32_t grow_g = std::max(b->stage1_mapped_groups, need_g);
            if (grow_g > b->stage1_mapped_groups) {
                if (!ggml_backend_cuda_kv_tier_map_groups(buffer, grow_g, nullptr)) {
                    GGML_ABORT("%s: failed to map Stage 1 VMM pages up to %u groups (OOM)", __func__, grow_g);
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
    if (!e->use_device_map) {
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
    if (b->copy_stream != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(b->copy_stream));
    }
    if (b->stage_stream != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(b->stage_stream));
        b->stage_pending = false;
        b->ahead_layer   = -1;
    }
    if (e) {
        e->mirror_valid = false;
    }
    CUDA_CHECK(cudaDeviceSynchronize());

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
        } else if (rec < vmm_mapped_rec_cap) {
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
    auto * b = static_cast<kv_tier_buffer *>(buffer->context);
    auto * e = kv_tier_entry(tensor);
    ggml_cuda_set_device(b->device);
    if (b->copy_stream != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(b->copy_stream));
    }
    if (b->stage_stream != nullptr) {
        CUDA_CHECK(cudaStreamSynchronize(b->stage_stream));
        b->stage_pending = false;
        b->ahead_layer   = -1;
    }
    if (e) {
        e->mirror_valid = false;
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    const uintptr_t tensor_off = e ? size_t(reinterpret_cast<uintptr_t>(tensor->data) - reinterpret_cast<uintptr_t>(e->vmm_ptr)) : 0;
    const size_t abs_off = tensor_off + offset;

    if (b->stage == GGML_KV_TIER_STAGE1_FULL_VRAM || !e || !e->host_cpu) {
        if (b->vmm && e) {
            const uint32_t need_g = std::min<uint32_t>(e->records,
                    uint32_t((abs_off + size + b->type->spec.record_stride - 1) / b->type->spec.record_stride));
            const uint32_t grow_g = std::max(b->stage1_mapped_groups, need_g);
            if (grow_g > b->stage1_mapped_groups) {
                if (!ggml_backend_cuda_kv_tier_map_groups(buffer, grow_g, nullptr)) {
                    GGML_ABORT("%s: failed to map Stage 1 VMM pages up to %u groups (OOM)", __func__, grow_g);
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
    if (!e->use_device_map) {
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

static ggml_backend_buffer_t kv_tier_buft_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    auto * t = static_cast<kv_tier_type *>(buft->context);
    auto b = std::make_unique<kv_tier_buffer>();
    b->device         = t->device;
    b->physical       = t->physical;
    b->type           = t;
    b->vmm_page       = t->vmm_page;
    b->stage          = GGML_KV_TIER_STAGE1_FULL_VRAM;
    b->in_place_codec = is_inplace_spec(t->spec);

    if (size == 0) {
        return ggml_backend_buffer_init(buft, kv_tier_buffer_i, b.release(), size);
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
    // R3-H2: Initialize backend hard VRAM reserve floor so direct backend writes can never breach the card cap.
    {
        ggml_cuda_set_device(t->device);
        size_t dfree = 0, dtotal = 0;
        if (cudaMemGetInfo(&dfree, &dtotal) == cudaSuccess && dtotal > 0) {
            constexpr size_t MiB = size_t(1) << 20;
            const char * hl = std::getenv("LLAMA_KV_TIER_HEADLESS");
            const bool headless = hl && hl[0] && std::atoi(hl) != 0;
            if (dtotal >= 20480u * MiB) {
                b->hard_reserve_bytes = std::max<size_t>(512u * MiB, dtotal > 23552u * MiB ? (dtotal - 23552u * MiB) : 0u);
            } else {
                b->hard_reserve_bytes = headless ? (500u * MiB) : (1024u * MiB);
            }
        }
    }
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
    ggml_cuda_elastic_first_ranges(off, len, n);
}

ggml_backend_buffer_type_t ggml_backend_cuda_kv_tier_buffer_type(
        ggml_backend_dev_t dev, const ggml_kv_tier_spec * spec) {
    if (!dev || !spec) {
        return nullptr;
    }
    if (spec->unit_cells == 0 || spec->record_cells == 0 ||
        (spec->record_cells % spec->unit_cells) != 0 ||
        spec->heads_local == 0 || spec->record_stride == 0 ||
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

bool ggml_cuda_kv_tier_is_buft(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && buft->iface.get_name == kv_tier_buft_name;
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

// Launch Stage 3 shared staging copy either asynchronously on event-ordered stage_stream (overlapping with
// hot-slot copy on ctx.stream()) when outside CUDA graph capture, or directly on ctx.stream() during capture (H7).
static void kv_tier_launch_staged_copy(
        ggml_backend_cuda_context & ctx, kv_tier_buffer * b, kv_tier_tensor * e,
        const int32_t * skip_ahead = nullptr) {
    if (!e || !e->device_map || e->map.base.stage_n == 0) {
        return;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap));
    if (cap == cudaStreamCaptureStatusNone && b && b->stage_stream && b->prep_ready_ev && b->stage_done_ev) {
        CUDA_CHECK(cudaEventRecord(b->prep_ready_ev, ctx.stream()));
        CUDA_CHECK(cudaStreamWaitEvent(b->stage_stream, b->prep_ready_ev, 0));
        kv_tier_copy_staged_kernel<<<dim3(128, e->map.base.heads), 128, 0, b->stage_stream>>>(e->device_map, skip_ahead);
        CUDA_CHECK(cudaEventRecord(b->stage_done_ev, b->stage_stream));
        b->stage_pending = true;
    } else {
        kv_tier_copy_staged_kernel<<<dim3(128, e->map.base.heads), 128, 0, ctx.stream()>>>(e->device_map, skip_ahead);
    }
}

void ggml_cuda_kv_tier_join(ggml_backend_cuda_context & ctx, const ggml_tensor * body) {
    auto * b = kv_tier_buf_from_tensor(body);
    if (!b || !b->stage_pending || !b->stage_done_ev) {
        return;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap));
    if (cap == cudaStreamCaptureStatusNone) {
        CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), b->stage_done_ev, 0));
        b->stage_pending = false;
    }
}

void ggml_cuda_kv_tier_refresh(ggml_backend_cuda_context & ctx, const ggml_tensor * body) {
    auto * e = kv_tier_entry(body);
    auto * b = kv_tier_buf_from_tensor(body);
    if (!e || !b || !e->device_map) {
        return; // Stage 1: immediate host no-op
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

// R3-H4: Scatter persistent logical unit scores (already reduced into meta_pool inside ingest_scores())
// into physical unit_imp[] inside prepare_* using the scheduler-managed device-local `dev_desc`!
static void kv_tier_flush_paged_scores(
        ggml_backend_cuda_context & ctx, kv_tier_tensor * e, const int32_t * dev_desc) {
    if (!e || !dev_desc || !e->has_logical_scores || !e->logical_unit_imp || !e->map.unit_imp) {
        return;
    }
    const uint32_t n_blocks = std::max<uint32_t>(1u, (e->total_units + 255u) / 256u);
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
    if (!e || !e->use_device_map || !e->device_map || e->map.base.cells != GGML_QSA_PAGE_CELLS) {
        return; // Stage 1: immediate host no-op
    }
    const auto * mask = dst->src[3];
    const auto * ids  = dst->src[7];
    const int queries = int(dst->src[0]->ne[1]);
    if (queries > 8 || !ids || !mask) {
        CUDA_CHECK(cudaMemsetAsync(e->map.base.ctl + 3, 0, sizeof(uint32_t), ctx.stream()));
        return;
    }
    int mask_kind = 0;
    int mask_n    = int(mask->ne[0]);
    const ggml_tensor * resolve_ids = ids;
    if (mask->type == GGML_TYPE_I32) {
        mask_n = ggml_get_op_params_i32(dst, 6);
        if (ggml_cuda_flash_attn_ext_sj_kvarn_compact_direct_sel_skip_rows_mask(ctx, dst) &&
                dst->src[8] && dst->src[8]->type == GGML_TYPE_I32) {
            resolve_ids = dst->src[8];
            mask_kind   = 2;
        } else {
            mask_kind = 1;
        }
    }
    const int32_t * dev_desc = static_cast<const int32_t *>(dst->src[6]->data);
    kv_tier_flush_paged_scores(ctx, e, dev_desc);
    // Wait for any previous layer's async staging using the shared stage buffer before resetting it.
    ggml_cuda_kv_tier_join(ctx, dst->src[5]);
    if (e->map.base.stage_n > 0) {
        kv_tier_stage_reset_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
    }
    kv_tier_begin_epoch_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
    kv_tier_mark_qsa_kernel<<<1, 1024, 0, ctx.stream()>>>(
            e->device_map, dev_desc,
            static_cast<const int32_t *>(resolve_ids->data), resolve_ids->nb[1],
            int(resolve_ids->ne[0]), queries,
            static_cast<const char *>(mask->data), mask->nb[1], mask_n, mask_kind);
    kv_tier_assign_clock_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
    // Overlap staging copy on stage_stream with hot-slot copy on ctx.stream(), then JOIN before attention! (R2-B1)
    kv_tier_launch_staged_copy(ctx, b, e);
    kv_tier_copy_assigned_kernel<<<dim3(128, e->map.base.heads), 128, 0, ctx.stream()>>>(e->device_map);
    ggml_cuda_kv_tier_join(ctx, dst->src[5]);
    CUDA_CHECK(cudaGetLastError());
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
    if (e->map.base.stage_n > 0) {
        kv_tier_stage_reset_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
    }
    kv_tier_begin_epoch_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
    kv_tier_mark_strip_lists_kernel<<<1, 1024, 0, ctx.stream()>>>(e->device_map, desc, lists, n_lists, list_stride);
    kv_tier_assign_clock_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
    // Overlap staging copy on stage_stream with hot-slot copy on ctx.stream(), then JOIN before attention! (R2-B1)
    kv_tier_launch_staged_copy(ctx, b, e);
    kv_tier_copy_assigned_kernel<<<dim3(128, e->map.base.heads), 128, 0, ctx.stream()>>>(e->device_map);
    ggml_cuda_kv_tier_join(ctx, body);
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
    const auto * mask = dst->src[3];
    const int queries = int(dst->src[0]->ne[1]);
    // Prefill (> 8 rows) or missing/unsupported mask: skip CLOCK/stage thrash (kernel reads master directly)
    if (queries > 8 || !mask || (mask->type != GGML_TYPE_F16 && mask->type != GGML_TYPE_I32) || mask->ne[3] != 1) {
        ggml_cuda_kv_tier_join(ctx, dst->src[5]);
        if (e->map.base.stage_n > 0) {
            kv_tier_stage_reset_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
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

    // R3-M4: Consume DMA-prefetched stage records if ggml_cuda_kv_tier_page_ahead() preloaded this layer!
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap));
    const bool use_ahead = (cap == cudaStreamCaptureStatusNone && b &&
                            b->ahead_layer == e->map.base.layer &&
                            e->ahead_applied != nullptr && e->map.base.stage_n > 0);
    if (use_ahead) {
        b->ahead_layer = -1;
    }
    if (e->map.base.stage_n > 0) {
        kv_tier_stage_reset_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
        if (use_ahead) {
            kv_tier_apply_ahead_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map, e->ahead_applied);
        }
    }
    kv_tier_begin_epoch_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
    const uint32_t warps_per_blk = 4;
    const uint32_t n_blocks = std::max<uint32_t>(1u, (e->records + warps_per_blk - 1u) / warps_per_blk);
    kv_tier_mark_page_mask_kernel<<<n_blocks, warps_per_blk * WARP_SIZE, 0, ctx.stream()>>>(
            e->device_map, dev_desc,
            static_cast<const char *>(mask->data), mask->nb[1], mask->nb[2],
            nrows, nheads_mask, mask_n, mask_kind);
    kv_tier_assign_clock_kernel<<<1, 256, 0, ctx.stream()>>>(e->device_map);
    // Overlap staging copy on stage_stream with hot-slot copy on ctx.stream(), then JOIN before attention! (R2-B1)
    kv_tier_launch_staged_copy(ctx, b, e, use_ahead ? e->ahead_applied : nullptr);
    kv_tier_copy_assigned_kernel<<<dim3(128, e->map.base.heads), 128, 0, ctx.stream()>>>(e->device_map);
    ggml_cuda_kv_tier_join(ctx, dst->src[5]);

    // R3-M4: Record non-blocking D2H mirror of this layer's staged records for next-token copy-engine DMA ahead!
    if (cap == cudaStreamCaptureStatusNone && b && b->in_place_codec && b->copy_stream &&
        e->ahead_mirror != nullptr && e->mirror_done != nullptr && e->map.base.stage_n > 0 &&
        b->stage_buf2 != nullptr) {
        CUDA_CHECK(cudaEventRecord(b->prep_ready_ev, ctx.stream()));
        CUDA_CHECK(cudaStreamWaitEvent(b->copy_stream, b->prep_ready_ev, 0));
        CUDA_CHECK(cudaMemcpyAsync(e->ahead_mirror, e->map.base.stage_ctl, sizeof(int32_t),
                cudaMemcpyDeviceToHost, b->copy_stream));
        CUDA_CHECK(cudaMemcpyAsync(e->ahead_mirror + 1, e->map.base.stage_page,
                size_t(e->map.base.stage_n) * sizeof(int32_t), cudaMemcpyDeviceToHost, b->copy_stream));
        CUDA_CHECK(cudaEventRecord(e->mirror_done, b->copy_stream));
        e->mirror_valid = true;
    }
    CUDA_CHECK(cudaGetLastError());
}

// R3-M4: Copy-engine DMA stage-ahead for double-buffered 128-cell low-bit tiered KV bodies (called after attention).
void ggml_cuda_kv_tier_page_ahead(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    if (!dst || !dst->src[5] || !dst->src[6] || dst->src[0]->ne[1] > 8) {
        return;
    }
    auto * e = kv_tier_entry(dst->src[5]);
    auto * b = kv_tier_buf_from_tensor(dst->src[5]);
    if (!e || !b || !e->use_device_map || !b->in_place_codec ||
        b->stage != GGML_KV_TIER_STAGE3_HYBRID || !b->stage_buf2 ||
        !b->stage_stream || !b->prep_ready_ev || !b->stage_done_ev || b->stage_pending) {
        return;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap));
    if (cap != cudaStreamCaptureStatusNone) {
        return;
    }
    const size_t next_li = size_t(e->map.base.layer + 1);
    if (next_li >= b->tensors.size()) {
        return;
    }
    auto * next = b->tensors[next_li].get();
    if (!next || !next->mirror_valid || !next->ahead_mirror || !next->ahead_applied ||
        !next->mirror_done || !next->host_cpu || next->map.base.stage == e->map.base.stage) {
        return;
    }
    const cudaError_t q = cudaEventQuery(next->mirror_done);
    if (q != cudaSuccess) {
        if (cudaPeekAtLastError() == q) (void) cudaGetLastError();
        return;
    }
    const uint32_t sn = next->map.base.stage_n;
    const uint32_t raw_n = std::min<uint32_t>(uint32_t(std::max(0, next->ahead_mirror[0])), sn);
    if (raw_n == 0) {
        return;
    }
    std::vector<int32_t> sorted;
    sorted.reserve(raw_n);
    for (uint32_t i = 0; i < raw_n; ++i) {
        const int32_t r = next->ahead_mirror[1 + i];
        if (r >= 0 && uint32_t(r) < next->records) {
            sorted.push_back(r);
        }
    }
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    if (sorted.empty()) {
        return;
    }
    std::vector<int32_t> applied(sorted.size() + 1);
    applied[0] = int32_t(sorted.size());
    std::memcpy(applied.data() + 1, sorted.data(), sorted.size() * sizeof(int32_t));

    // Fork copy-engine DMA onto stage_stream after ctx.stream(), coalescing adjacent records!
    CUDA_CHECK(cudaEventRecord(b->prep_ready_ev, ctx.stream()));
    CUDA_CHECK(cudaStreamWaitEvent(b->stage_stream, b->prep_ready_ev, 0));
    const size_t stride = next->map.base.stride;
    for (size_t j = 0; j < sorted.size(); ) {
        size_t run = 1;
        while (j + run < sorted.size() && sorted[j + run] == sorted[j] + int32_t(run)) {
            ++run;
        }
        CUDA_CHECK(cudaMemcpyAsync(
                next->map.base.stage + j * stride,
                next->host_cpu + size_t(sorted[j]) * stride,
                run * stride, cudaMemcpyHostToDevice, b->stage_stream));
        j += run;
    }
    CUDA_CHECK(cudaMemcpyAsync(next->ahead_applied, applied.data(),
            applied.size() * sizeof(int32_t), cudaMemcpyHostToDevice, b->stage_stream));
    CUDA_CHECK(cudaEventRecord(b->stage_done_ev, b->stage_stream));
    b->stage_pending = true;
    b->ahead_layer   = int32_t(next_li);
}

void ggml_cuda_kv_tier_graph_begin(ggml_backend_cuda_context & ctx) {
    if (g_kv_tier_active_buffers.load(std::memory_order_acquire) == 0u) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_kv_tier_buffers_mutex);
    for (auto * b : g_kv_tier_buffers) {
        if (!b || b->device != ctx.device) {
            continue;
        }
        if (b->stage_pending && b->stage_done_ev) {
            CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), b->stage_done_ev, 0));
            b->stage_pending = false;
        }
        b->ahead_layer = -1;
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
    g_kv_tier_score_map[scores] = { body, score_unit_cells, sink_cells, paged };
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
            e->has_logical_scores = false;
        }
        g_kv_tier_score_map.erase(it);
        g_kv_tier_score_sink_count.store((uint32_t) g_kv_tier_score_map.size(), std::memory_order_release);
    }
}

void ggml_cuda_kv_tier_ingest_scores(ggml_backend_cuda_context & ctx, const ggml_tensor * scores) {
    // Zero-overhead fast path in Stage 1 or when LLAMA_KV_TIER is off (no mutex lock!)
    if (g_kv_tier_active_buffers.load(std::memory_order_acquire) == 0u ||
        g_kv_tier_score_sink_count.load(std::memory_order_acquire) == 0u ||
        !scores || scores->type != GGML_TYPE_F32) {
        return;
    }
    // Skip large prefill batches (O(n_rows) cost not needed; decode steps <= 8 rows drive hot EMA)
    if (scores->ne[1] <= 0 || scores->ne[1] > 8) {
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
    const int64_t n_su       = scores->ne[0];
    const int64_t n_rows     = scores->ne[1];
    const int64_t row_stride = int64_t(scores->nb[1] / sizeof(float));
    const uint32_t n_blocks  = std::max<uint32_t>(1u, (e->total_units + 255u) / 256u);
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
        e->has_logical_scores = true;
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
    out->active_slots      = b->target_hot_units;
    out->stage_units       = b->stage_units;
    out->n_layers          = uint32_t(b->tensors.size());
    out->mapped_groups     = b->stage1_mapped_groups;
    out->vmm_reserved      = b->vmm_size;
    out->vmm_mapped        = b->vmm ? ggml_cuda_elastic_mapped(b->vmm) : 0;
    out->pinned_host_bytes = b->host_bytes;
    out->meta_vram_bytes   = b->meta_pool_bytes + b->stage_buf_bytes;
    out->evac_done_bytes   = b->evac_done_bytes;
    out->evac_total_bytes  = b->evac_total_bytes;
    out->graph_generation  = g_kv_tier_gen.load(std::memory_order_acquire);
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
    size_t growth_delta = 0;
    size_t hot_rounding = 0;
    size_t head_vmm_growth = 0;
    size_t host_total = 0;

    for (const auto & e : b->tensors) {
        host_total += align_up(e->nbytes, 256);
        const uint32_t layer_slots = std::max<uint32_t>(1u, std::min(eff_slots, e->total_units));
        meta_for_slots  += kv_tier_meta_layout(e.get(), layer_slots, eff_stage, spec, nullptr);
        meta_zero_slots += kv_tier_meta_layout(e.get(), 0u, eff_stage, spec, nullptr);

        // Exact per-layer 2 MiB VMM page delta for growing Stage 1 or repacked Stage 2 to grow_to_groups (R2-H2).
        if ((b->stage == GGML_KV_TIER_STAGE1_FULL_VRAM || (b->stage == GGML_KV_TIER_STAGE2_CUTOVER && !b->in_place_codec)) &&
            grow_to_groups > 0) {
            const uint32_t cur_g = b->stage1_mapped_groups;
            const uint32_t g = std::min(grow_to_groups, e->records);
            const size_t cur_pages = align_up(size_t(cur_g) * spec.record_stride, b->vmm_page) / b->vmm_page;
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

    out->vmm_growth_delta_bytes   = growth_delta;
    out->fixed_meta_bytes         = meta_zero_slots;
    out->per_slot_meta_bytes      = b->tensors.size() * (6u * sizeof(uint32_t)); // tags, stamp, ref, imp16, miss_page, miss_slot
    out->vmm_hot_rounding_bytes   = hot_rounding;
    out->cutover_peak_extra_bytes = meta_for_slots + stage_bytes + head_vmm_growth;
    out->pinned_host_total_bytes  = host_total;
    return true;
}

bool ggml_backend_cuda_kv_tier_set_hard_reserve(ggml_backend_buffer_t buf, size_t reserve_bytes) {
    if (!buf || !ggml_cuda_kv_tier_is_buft(buf->buft)) {
        return false;
    }
    auto * b = static_cast<kv_tier_buffer *>(buf->context);
    b->hard_reserve_bytes = std::max(b->hard_reserve_bytes, reserve_bytes);
    return true;
}

static bool kv_tier_check_hard_reserve_for_growth(const kv_tier_buffer * b, size_t delta_bytes) {
    if (delta_bytes == 0 || b->hard_reserve_bytes == 0) {
        return true;
    }
    ggml_cuda_set_device(b->device);
    size_t dfree = 0, dtotal = 0;
    if (cudaMemGetInfo(&dfree, &dtotal) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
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
        const size_t cur_p = align_up(size_t(std::min(prev_g, e->records)) * stride, b->vmm_page) / b->vmm_page;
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
    return true;
}

bool ggml_backend_cuda_kv_tier_map_groups(
        ggml_backend_buffer_t buf, uint32_t n_groups, ggml_backend_t owning_be) {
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
    // R3-H2: Enforce backend hard VRAM reserve on EVERY Stage 1 growth (including set_tensor / memset_tensor)!
    if (!kv_tier_check_hard_reserve_for_growth(b, delta_bytes)) {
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

bool ggml_backend_cuda_kv_tier_begin_cutover(
        ggml_backend_buffer_t buf, const ggml_kv_tier_cutover_params * params) {
    if (!buf || !params || !ggml_cuda_kv_tier_is_buft(buf->buft)) {
        return false;
    }
    auto * b = static_cast<kv_tier_buffer *>(buf->context);
    if (b->stage != GGML_KV_TIER_STAGE1_FULL_VRAM || b->tensors.empty()) {
        return false;
    }

    const auto & spec = b->type->spec;
    ggml_cuda_set_device(b->device);

    // H1: Snapshot Stage 1 head_pages up front so EVERY failure exit rolls back transactionally!
    std::vector<uint32_t> saved_head_pages(b->tensors.size(), 0u);
    for (size_t li = 0; li < b->tensors.size(); ++li) {
        saved_head_pages[li] = b->tensors[li]->head_pages;
    }
    auto rollback = [&]() -> bool {
        kv_tier_free_stage23_resources(b, /*preserve_head_pages=*/true);
        b->stage = GGML_KV_TIER_STAGE1_FULL_VRAM;
        for (size_t li = 0; li < b->tensors.size(); ++li) {
            b->tensors[li]->head_pages = saved_head_pages[li];
        }
        return false;
    };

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

    // 2. Determine per-layer slot count & shared staging size.
    const uint32_t max_units = b->tensors[0]->total_units;
    const uint32_t target_slots = std::max<uint32_t>(1u, std::min<uint32_t>(
            params->target_hot_units > 0 ? params->target_hot_units : max_units, max_units));
    const uint32_t stage_units = spec.allow_stage ? params->stage_units : 0u;
    b->target_hot_units = target_slots;
    b->stage_units      = stage_units;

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

    // 4. Shared on-card staging buffer (shared sequentially across layers; optional double buffer).
    if (stage_units > 0) {
        const size_t one_stage = size_t(stage_units) * spec.heads_local * spec.unit_head_bytes;
        if (cudaMalloc(&b->stage_buf, one_stage) != cudaSuccess) {
            (void) cudaGetLastError();
            return rollback();
        }
        b->stage_buf_bytes = one_stage;
        if (b->tensors.size() > 1) {
            if (cudaMalloc(&b->stage_buf2, one_stage) == cudaSuccess) {
                b->stage_buf_bytes += one_stage;
            } else {
                (void) cudaGetLastError();
                b->stage_buf2 = nullptr;
            }
        }
    }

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

    // 6. Initialize per-layer descriptors, head VMM page bounds, and Stage 2 evacuation queues.
    size_t meta_off = 0;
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
        tm.admit_2hit    = params->admit_2hit ? 1u : 0u;
        tm.imp_lookahead = std::max<uint32_t>(1u, std::min<uint32_t>(params->imp_lookahead, 8u));

        const size_t slot_vmm_bytes = size_t(layer_slots) * spec.heads_local * spec.unit_head_bytes;
        const uint32_t prev_mapped_pages = saved_head_pages[li];
        e->head_pages = uint32_t(align_up(slot_vmm_bytes, b->vmm_page) / b->vmm_page);

        const uint32_t mapped_rec_cap = uint32_t(std::min<size_t>(e->records,
                (size_t(prev_mapped_pages) * b->vmm_page) / spec.record_stride));
        const uint32_t n_sealed_req = params->n_sealed_records > 0
                ? std::min(params->n_sealed_records, e->records)
                : e->records;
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

        if (inplace) {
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

        // R3-M4: Allocate pinned mirror + event for double-buffered 128-cell copy-engine DMA stage-ahead.
        if (inplace && stage_units > 0 && b->stage_buf2 != nullptr) {
            if (cudaHostAlloc(&e->ahead_mirror, size_t(stage_units + 1u) * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess ||
                cudaEventCreateWithFlags(&e->mirror_done, cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                if (e->ahead_mirror) { (void) cudaFreeHost(e->ahead_mirror); e->ahead_mirror = nullptr; }
                if (e->mirror_done)  { (void) cudaEventDestroy(e->mirror_done); e->mirror_done = nullptr; }
            } else {
                std::memset(e->ahead_mirror, 0, size_t(stage_units + 1u) * sizeof(int32_t));
            }
        }
    }

    b->stage = GGML_KV_TIER_STAGE2_CUTOVER;
    if (!kv_tier_update_vmm_ranges(b, nullptr)) {
        return rollback();
    }
    if (inplace) {
        b->use_device_map = true;
        b->type->active_tiered_buffers.fetch_add(1u, std::memory_order_acq_rel);
        g_kv_tier_active_buffers.fetch_add(1u, std::memory_order_acq_rel);
    }
    // R2-B2: Unconditionally bump graph generation at Stage 1 -> Stage 2 (both in-place AND repacked)
    // so any previously captured Stage 1 seal graph recaptures with kv_tier_mark_dirty_vmm_kernel!
    g_kv_tier_gen.fetch_add(1ULL, std::memory_order_acq_rel);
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

    const auto & spec   = b->type->spec;
    const size_t stride = spec.record_stride;
    const size_t budget = urgent ? std::numeric_limits<size_t>::max()
                                 : std::max(stride, quantum_bytes);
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
                        e->host_valid[r] = 0;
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

        // H7: Collect records to D2H up to bounded quantum, then coalesce contiguous runs into batched DMA!
        std::vector<uint32_t> to_copy;
        while (e->evac_cursor < e->evac_order.size() && copied_this_step < budget) {
            const uint32_t r = e->evac_order[e->evac_cursor++];
            if (r < e->in_evac_queue.size()) {
                e->in_evac_queue[r] = 0;
            }
            if (e->host_valid[r] != 0) {
                if (b->in_place_codec && r >= e->map.base.slots &&
                    r < e->vmm_table_live.size() && e->vmm_table_live[r] != 0) {
                    batch_recs.push_back(r);
                }
                continue;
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
                CUDA_CHECK(cudaMemcpyAsync(
                        e->host_cpu + size_t(run_start) * stride,
                        e->vmm_ptr  + size_t(run_start) * stride,
                        size_t(run_len) * stride, cudaMemcpyDeviceToHost, b->copy_stream));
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
        // B4 final check: copy any record dirtied between the last step and Stage 3 commit!
        for (auto & e : b->tensors) {
            kv_tier_drain_dirty_vmm(b, e.get());
            while (e->evac_cursor < e->evac_order.size()) {
                const uint32_t r = e->evac_order[e->evac_cursor++];
                e->in_evac_queue[r] = 0;
                if (e->host_valid[r] == 0) {
                    CUDA_CHECK(cudaMemcpyAsync(
                            e->host_cpu + size_t(r) * stride,
                            e->vmm_ptr  + size_t(r) * stride,
                            stride, cudaMemcpyDeviceToHost, b->copy_stream));
                    e->host_valid[r] = 1;
                    b->evac_done_bytes += stride;
                }
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(b->copy_stream));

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
        b->type->active_tiered_buffers.fetch_add(1u, std::memory_order_acq_rel);
        g_kv_tier_active_buffers.fetch_add(1u, std::memory_order_acq_rel);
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
        const uint32_t a_val = admit_2hit ? 1u : 0u;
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
        b->stage_pending = false;
        b->ahead_layer   = -1;
    }
    const auto & spec = b->type->spec;
    for (auto & e : b->tensors) {
        e->mirror_valid = false;
        const uint32_t old_slots = e->map.base.slots;
        const uint32_t new_slots = std::max<uint32_t>(1u, std::min(new_hot_units, old_slots));
        if (new_slots >= old_slots) {
            continue;
        }
        const uint32_t n_evict = old_slots - new_slots;
        const uint32_t nblk = std::max<uint32_t>(1u, (n_evict + 255u) / 256u);
        kv_tier_shrink_slots_kernel<<<nblk, 256, 0, b->copy_stream>>>(e->device_map, new_slots, old_slots);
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
    }
    kv_tier_begin_epoch_kernel<<<1, 256>>>(e->device_map);
    const uint32_t nb = std::max<uint32_t>(1u, (n_units + 255u) / 256u);
    kv_tier_mark_units_body_kernel<<<nb, 256>>>(e->device_map, d_ids, d_scores, n_units);
    kv_tier_assign_clock_kernel<<<1, 256>>>(e->device_map);
    kv_tier_copy_assigned_kernel<<<dim3(64, e->map.base.heads), 128>>>(e->device_map);
    if (e->map.base.stage_n > 0) {
        kv_tier_copy_staged_kernel<<<dim3(64, e->map.base.heads), 128>>>(e->device_map);
    }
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
    kv_tier_copy_assigned_kernel<<<dim3(64, e->map.base.heads), 128, 0, cap_stream>>>(e->device_map);
    if (e->map.base.stage_n > 0) {
        kv_tier_copy_staged_kernel<<<dim3(64, e->map.base.heads), 128, 0, cap_stream>>>(e->device_map);
    }
    CUDA_CHECK(cudaStreamEndCapture(cap_stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    // Launch #1 (with original policy)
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
    CUDA_CHECK(cudaMemsetAsync(e->map.unit_imp, 0, e->total_units * sizeof(uint16_t), ctx.stream()));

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

#else // !GGML_USE_VMM || GGML_USE_HIP || GGML_USE_MUSA (R3-B1: clean HIP/MUSA/no-VMM compilation stubs)

bool ggml_backend_cuda_kv_tier_vmm_available(ggml_backend_dev_t) { return false; }
void ggml_backend_cuda_kv_tier_first_ranges(const size_t *, const size_t *, int) {}
ggml_backend_buffer_type_t ggml_backend_cuda_kv_tier_buffer_type(ggml_backend_dev_t, const ggml_kv_tier_spec *) { return nullptr; }
bool ggml_cuda_kv_tier_is_buft(ggml_backend_buffer_type_t) { return false; }
bool ggml_cuda_kv_tier_buft_is_tiered(ggml_backend_buffer_type_t) { return false; }
bool ggml_cuda_kv_tier_is_tensor(const ggml_tensor *) { return false; }
bool ggml_cuda_kv_tier_is_active_strip(const ggml_tensor *) { return false; }
const char * ggml_cuda_kv_tier_body(const ggml_tensor * body) { return body ? static_cast<const char *>(body->data) : nullptr; }
uint8_t * ggml_cuda_kv_tier_seal_output(const ggml_tensor * dst) { return dst ? static_cast<uint8_t *>(dst->data) : nullptr; }
const int32_t * ggml_cuda_kv_tier_table(const ggml_tensor *, uint32_t *) { return nullptr; }
uint64_t ggml_cuda_kv_tier_generation() { return 0ULL; }
bool ggml_cuda_kv_tier_graph_matches(const void *, const void *, bool) { return true; }
void ggml_cuda_kv_tier_prepare_qsa(ggml_backend_cuda_context &, const ggml_tensor *) {}
void ggml_cuda_kv_tier_prepare_page(ggml_backend_cuda_context &, const ggml_tensor *) {}
void ggml_cuda_kv_tier_prepare_strip(ggml_backend_cuda_context &, const ggml_tensor *, const int32_t *, const int32_t *) {}
void ggml_cuda_kv_tier_prepare_strip_multi(ggml_backend_cuda_context &, const ggml_tensor *, const int32_t *, const int32_t *, int, int) {}
void ggml_cuda_kv_tier_join(ggml_backend_cuda_context &, const ggml_tensor *) {}
void ggml_cuda_kv_tier_refresh(ggml_backend_cuda_context &, const ggml_tensor *) {}
void ggml_cuda_kv_tier_page_ahead(ggml_backend_cuda_context &, const ggml_tensor *) {}
void ggml_cuda_kv_tier_graph_begin(ggml_backend_cuda_context &) {}
void ggml_backend_cuda_kv_tier_bind_scores(const ggml_tensor *, const ggml_tensor *, uint32_t, uint32_t, bool) {}
void ggml_backend_cuda_kv_tier_unbind_scores(const ggml_tensor *) {}
void ggml_cuda_kv_tier_ingest_scores(ggml_backend_cuda_context &, const ggml_tensor *) {}
bool ggml_backend_cuda_kv_tier_get_stats(ggml_backend_buffer_t, ggml_kv_tier_stats *) { return false; }
bool ggml_backend_cuda_kv_tier_set_hard_reserve(ggml_backend_buffer_t, size_t) { return false; }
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

#endif
