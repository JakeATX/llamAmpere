#pragma once

#include "ggml-backend.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_moe_cache_config {
    size_t budget_bytes;
    size_t reserve_bytes;
    size_t minimum_slab_bytes;
    size_t min_expert_bytes;
    // 0 lets each selected device raise or lower the admission floor.
    int32_t min_expert_explicit;
    int32_t max_batch;
    int32_t min_compute_capability;
    // minimum number of selected devices the session needs; 1 for every mode,
    // automatic mode still enforces its 1 GiB slab floor per device
    int32_t min_devices;
    // -1 selects the provider policy; 0..8 is a fixed total per node.
    int32_t overlap_cpu_rows;
};

struct ggml_moe_cache_device_caps {
    int32_t logical_device;
    int32_t physical_device;
    int32_t compute_capability;
    // Effective admission floor for this device and configuration.
    size_t min_expert_bytes;
};

struct ggml_moe_cache_shape_caps {
    size_t scratch_bytes;
    size_t pool_bytes;
    size_t minimum_bytes;
};

struct ggml_moe_cache_tensor_desc {
    const char * name;
    const void * data;
    // Host byte stride between experts; device storage uses the compact row bytes.
    size_t expert_size;
    int64_t n_in;
    int64_t n_out;
    int64_t n_expert;
    int32_t type;
};

// fork: immutable model-owned original expert copies, independent of scheduler sessions.
struct ggml_moe_resident_span {
    const void * host;
    const void * device;
    size_t size;
};

enum ggml_moe_cache_mode {
    GGML_MOE_CACHE_MODE_UNSPECIFIED = -1,
    GGML_MOE_CACHE_MODE_OFF = 0,
    GGML_MOE_CACHE_MODE_AUTO = 1,
    GGML_MOE_CACHE_MODE_ON = 2,
};

struct ggml_moe_cache_api {
    const void * owner;

    // fork: startup-only permanent residency. Creation requires a valid saved profile.
    void * (*resident_create)(void * device, const struct ggml_moe_cache_tensor_desc * tensors, int n_tensors, size_t budget);
    void (*resident_destroy)(void * resident);
    size_t (*resident_spans)(void * resident, struct ggml_moe_resident_span * spans, size_t capacity);
    // Mark only after an idle caller has safely discarded covered anonymous host pages.
    void (*resident_dropped)(void * resident, int (*on_restore)(void *), void * user_data);
    // Restore all missing host bytes that overlap a read, from the permanent GPU copy.
    int (*host_restore)(const void * data, size_t size);
    // Exact original bytes, on this device, or NULL. The model owns the result's lifetime.
    int (*resident_copy)(void * backend, struct ggml_tensor * dst, size_t offset, const void * host, size_t size);
    const void * (*resident_lookup)(const void * data, size_t size, void * device);

    // Read-only startup status; returns 1 for an active session, 0 for dormant.
    int (*session_status)(void * session, size_t * allocated_bytes);

    int (*query_config)(int automatic, size_t budget_mib, struct ggml_moe_cache_config * config);
    int (*query_device)(void * device, const struct ggml_moe_cache_config * config, struct ggml_moe_cache_device_caps * caps);
    int (*query_shape)(int wtype, int64_t n_in, int64_t n_out, int64_t n_expert, size_t expert_size, struct ggml_moe_cache_shape_caps * caps);
    // Fused SwiGLU path: 1 when this provider can fuse up * GLU(gate) for the
    // weight type. CUDA implements this and covers the canonical list exactly;
    // providers without a fused path leave it NULL.
    int (*query_fused)(int wtype);

    // The scheduler owns one cache session. backends contains the scheduler's actual backend set, so the provider can use only selected CUDA devices.
    void * (*session_create)(void * const * backends, int n_backends, const struct ggml_moe_cache_config * config);
    void   (*session_destroy)(void * session);
    // NULL and dormant sessions still create a suppressing thread-local scope.
    void   (*session_enter)(void * session);
    void   (*session_leave)(void * session);

    // Begin one CPU MUL_MAT_ID node. Returns an opaque plan, or NULL when the stock CPU path should handle the complete node.
    void * (*begin)(const char * tensor_name, const void * host_base, size_t expert_size,
                    int64_t n_in, int64_t n_out, int wtype, int64_t n_expert,
                    int64_t n_tokens, int64_t n_rows);

    // Mark cache hits and enqueue bounded demand fills for misses. A nonnegative slot index means that the row may be omitted from CPU work only if dispatch subsequently succeeds.
    int (*plan)(void * node, const int32_t * ids, int n_ids, int32_t * slot_idx);

    // Dispatch all planned hit rows. Returns 1 only after the complete GPU operation has been accepted.
    // On 0, the caller must restore every row to the normal CPU mapping before worker threads start.
    int (*dispatch)(void * node, int wtype, int64_t n_in, int64_t n_out, int n_hits,
                    const int32_t * slot_idx, const float * const * act_rows);

    // Copy GPU results into dst_rows. On 0, the caller must recompute every skipped row on the CPU.
    int (*collect)(void * node, int n_hits, float * const * dst_rows, int64_t n_out);

    // Releases slot pins and all per-node ownership. Must be called exactly once for every non-NULL begin result, on every success or failure path.
    void (*end)(void * node);

    // Dispatch one fused up * GLU(gate) operation over experts resident for both tensors. This is used only after the CPU backend proves that the two MUL_MAT_ID nodes and GLU form an elidable subgraph. ids and act_rows contain n_rows flattened token-major routed rows. Returns a regular node accepted by collect/end and marks the skipped logical rows in hit_mask.
    void * (*fused_begin)(const struct ggml_moe_cache_tensor_desc * up,
                          const struct ggml_moe_cache_tensor_desc * gate,
                          int glu_op, float up_min, float up_max,
                          float gate_min, float gate_max,
                          const int32_t * ids, int n_rows, int64_t n_tokens,
                          const float * const * act_rows, uint64_t * hit_mask);

    // Host buffer mutation or teardown notification. Sessions cancel or finish any fill that still reads the supplied range before this call returns.
    void (*invalidate)(const void * base, size_t size);

    // Fill free slots from ranked prompt usage without adding synthetic decode observations. NULL counts loads an optional provider profile.
    int (*warm)(void * session, const struct ggml_moe_cache_tensor_desc * tensors,
                const uint64_t * const * counts, int n_tensors);

    // Explicit idle-boundary diagnostic only; optional and disabled by the caller.
    void (*print_stats)(void * session);

    // fork: optional fixed device tables; preparation maps only nonresident experts.
    int (*device_prepare)(void * session, const struct ggml_moe_cache_tensor_desc * tensors, int n_tensors);
    int (*device_supports)(void * session, void * backend, const struct ggml_tensor * op);

    // Planned decode limit, including before deferred device preparation.
    int (*decode_capacity)(void * session, int64_t n_expert_used, const int32_t * types, int n_types);

    // Idle-turn lending only: release low-use slots, then restore capacity after prompt scratch is freed.
    size_t (*trim)(void * session, size_t bytes);
    size_t (*restore)(void * session);

    // Experimental decode prefetch. IDs arrive in GPU score order. No math is skipped.
    void (*prefetch)(void * session, const struct ggml_moe_cache_tensor_desc * tensors, int n_tensors,
                     const int32_t * ids, int n_ids, int source_layer, int target_layer, int automatic);
    // Called at layer entry and after real routing; ids == NULL marks layer entry.
    void (*prefetch_observe)(void * session, int layer, const int32_t * ids, int n_ids);
    void (*prefetch_configure)(void * session, int mode);

    // A prompt returned a suspended pool; the replacement session is past startup.
    void (*prompt_resume)(void * session);

    // Optional residency probe for the expert keep policy (#215/#217). For each ids[i], sets resident[i] to 1 when that
    // expert of the tensor is valid in the active session's device pool right now, else 0. No side effects: no fills,
    // no demand counts, no LRU or pin changes. Returns the number of resident ids. NULL means nothing is resident.
    int (*resident)(const struct ggml_moe_cache_tensor_desc * tensor, const int32_t * ids, int n_ids, uint8_t * resident);

    // LOSSY route-rank cutoff for the session's decode windows (--moe-skip-tail). 0 = exact. With rank R > 0, an
    // expert that is not resident on the device and that no token of the window ranks below R is left out: its
    // output rows are zero and its weights are never read. mass independently enables the environment-selected
    // weight-budget policy; rank 0 and mass false keep the window exact. NULL means always exact.
    void (*set_skip_tail)(void * session, int rank, bool mass);

    // Window kind hint, set before each graph: true for a decode / verify window (every token an output, at most 8
    // tokens per sequence), false for prompt chunks. Host policies that must learn from decode only read it
    // (GGML_MOE_SWAP_ASYNC_AUTO). Never changes what is computed. NULL means no hint.
    void (*set_decode_window)(void * session, bool decode);
    // Layer split: the experts of "blk.<layer>." tensors are cached only on this backend's device. Optional.
    void (*set_layer_device)(void * session, int layer, void * backend);

    // Copy the experts flagged in used from this backend's device tables into dst (expert e at e * dst_stride).
    // Returns 1 when every flagged expert was resident on that device and is queued on the backend's stream;
    // 0 when nothing was copied. Optional.
    int (*device_copy)(void * session, void * backend, struct ggml_tensor * dst, const void * host_base,
                       const uint8_t * used, int64_t n_expert, size_t dst_stride);
};

// plan() slot index for a row the route-rank cutoff left out: the caller writes a zero row and does no work.
#define GGML_MOE_CACHE_SKIP (-2)

// True when no token of the window ranks expert ids[index] below rank (ids are [n_tokens][top_k] in descending
// router score order). Rank 0 or rank >= top_k never skips.
static inline bool ggml_moe_cache_tail_rank_ok(const int32_t * ids, int n_ids, int n_tokens, int index, int rank) {
    if (!ids || n_tokens < 1 || n_ids < n_tokens || n_ids % n_tokens != 0 || index < 0 || index >= n_ids) {
        return false;
    }
    const int top_k = n_ids / n_tokens;
    if (rank <= 0 || rank >= top_k) {
        return false;
    }
    for (int i = 0; i < n_ids; ++i) {
        if (ids[i] == ids[index] && i % top_k < rank) {
            return false;
        }
    }
    return true;
}

// Sets the rank cutoff and weight-budget enable; synchronizes only when either value or the session changes.
GGML_API void ggml_backend_sched_moe_cache_set_skip_tail(ggml_backend_sched_t sched, int rank, bool mass);

// Window kind hint (see set_decode_window); a plain store, no synchronization.
GGML_API void ggml_backend_sched_moe_cache_set_decode_window(ggml_backend_sched_t sched, bool decode);

GGML_API void ggml_backend_sched_moe_cache_prefetch_configure(ggml_backend_sched_t sched, int mode);
GGML_API int ggml_backend_sched_moe_cache_warm(ggml_backend_sched_t sched,
        const struct ggml_moe_cache_tensor_desc * tensors,
        const uint64_t * const * counts, int n_tensors);

GGML_API void ggml_backend_sched_moe_cache_print_stats(ggml_backend_sched_t sched);
GGML_API int ggml_backend_sched_moe_cache_decode_capacity(ggml_backend_sched_t sched, int64_t n_expert_used,
        const int32_t * types, int n_types);

// Layer split: backends[il] runs layer il (NULL = no owner). The scheduler keeps the map and gives it to every
// session it makes. n_layer 0 clears it.
GGML_API void ggml_backend_sched_set_moe_cache_layer_backends(ggml_backend_sched_t sched,
        const ggml_backend_t * backends, int n_layer);

// For a copy callback: fill dst from experts that are resident on the backend's device. 1 = done, 0 = not done.
GGML_API int ggml_backend_sched_moe_cache_device_copy(ggml_backend_sched_t sched, ggml_backend_t backend,
        struct ggml_tensor * dst, const void * host_base, const uint8_t * used, int64_t n_expert, size_t dst_stride);

GGML_API int ggml_backend_sched_moe_cache_device_prepare(ggml_backend_sched_t sched,
        const struct ggml_moe_cache_tensor_desc * tensors, int n_tensors);

// The caller must discard graph results and captured backend graphs before resetting compute storage.
GGML_API bool ggml_backend_sched_reset_compute(ggml_backend_sched_t sched);
GGML_API size_t ggml_backend_sched_moe_cache_trim(ggml_backend_sched_t sched, size_t bytes);
GGML_API size_t ggml_backend_sched_moe_cache_restore(ggml_backend_sched_t sched);

// Canonical expert weight type set for the MoE cache. Every provider
// (CUDA/HIP, Vulkan, Metal) must accept exactly this set in query_shape and
// begin; a provider that silently accepts less produces silent partial
// coverage. Keep in sync with the CUDA kernel case tables in
// ggml-cuda/mmvq.cu: the plain dispatch tables
// (ggml_cuda_moe_cache_mmv_supported) and the fused SwiGLU tables
// (ggml_cuda_moe_cache_mmv_fused_supported) must both equal this list - a
// canonical type missing from the fused tables silently skips the fusion
// optimization. moe-cache.cu asserts both directions at registration time.
// enum tag form: ggml.h declares the type without a typedef, so bare
// ggml_type is invalid in C (ggml-cpu.c includes this header as C).
static const enum ggml_type ggml_moe_cache_types[] = {
    GGML_TYPE_Q1_0,
    GGML_TYPE_Q2_0,
    GGML_TYPE_Q4_0,
    GGML_TYPE_Q4_1,
    GGML_TYPE_Q5_0,
    GGML_TYPE_Q5_1,
    GGML_TYPE_Q8_0,
    GGML_TYPE_MXFP4,
    GGML_TYPE_NVFP4,
    GGML_TYPE_Q2_K,
    GGML_TYPE_Q3_K,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_IQ2_XXS,
    GGML_TYPE_IQ2_XS,
    GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_XXS,
    GGML_TYPE_IQ3_S,
    GGML_TYPE_IQ1_S,
    GGML_TYPE_IQ1_M,
    GGML_TYPE_IQ4_NL,
    GGML_TYPE_IQ4_XS,
    // fork AIPFIX D: AI+ unit experts (CUDA only; the slot table GEMV is ggml_cuda_moe_ai_table_mmv)
    GGML_TYPE_AIT2_U,
    GGML_TYPE_AIT2P_U,
    GGML_TYPE_AIT3_U,
    GGML_TYPE_AIT4_U,
    GGML_TYPE_AIT2_U2,
    GGML_TYPE_AIT3_U2,
    GGML_TYPE_AIT4_U2,
    GGML_TYPE_AIT2_U2_512,
    GGML_TYPE_AIT3_U2_512,
    GGML_TYPE_AIT4_U2_512,
    // AIF25_V3 / AIF25_V3_128 (CUDA SM >= 8.0 slot-table IMMA GEMV via ggml_cuda_moe_aif25_v3_table_mmv)
    GGML_TYPE_AIF25_V3,
    GGML_TYPE_AIF25_V3_128,
    // AIF35_V3 / AIF35_V3_128 (CUDA SM >= 8.0 slot-table IMMA GEMV via ggml_cuda_moe_aif35_v3_table_mmv)
    GGML_TYPE_AIF35_V3,
    GGML_TYPE_AIF35_V3_128,
};

static inline int ggml_moe_cache_wtype_count(void) {
    return (int) (sizeof(ggml_moe_cache_types) / sizeof(ggml_moe_cache_types[0]));
}

// Single source of truth for cacheable weight types. Providers call this from
// both query_shape and begin so the two gates cannot drift apart.
static inline int ggml_moe_cache_wtype_supported(int wtype) {
    for (int i = 0; i < ggml_moe_cache_wtype_count(); i++) {
        if ((int) ggml_moe_cache_types[i] == wtype) {
            return 1;
        }
    }
    return 0;
}

// AI+, AIF25_V3, and AIF35_V3 experts (~180-550 KiB per expert) have fast CUDA slot-table
// GEMV kernels and remain cacheable below the generic 512 KiB admission floor
// unless a minimum expert size was explicitly configured.
static inline int ggml_moe_cache_wtype_waives_min_expert_bytes(int wtype) {
    switch (wtype) {
        case GGML_TYPE_AIT2_U:
        case GGML_TYPE_AIT2P_U:
        case GGML_TYPE_AIT3_U:
        case GGML_TYPE_AIT4_U:
        case GGML_TYPE_AIT2_U2:
        case GGML_TYPE_AIT3_U2:
        case GGML_TYPE_AIT4_U2:
        case GGML_TYPE_AIT2_U2_512:
        case GGML_TYPE_AIT3_U2_512:
        case GGML_TYPE_AIT4_U2_512:
        case GGML_TYPE_AIF25_V3:
        case GGML_TYPE_AIF25_V3_128:
        case GGML_TYPE_AIF35_V3:
        case GGML_TYPE_AIF35_V3_128:
            return 1;
        default:
            return 0;
    }
}

GGML_API bool ggml_moe_cache_has_residents(void);

// fork AIPNEXTK BANKDROP: host byte ranges [begin, end) of always-resident bank experts whose RAM copy was dropped
// (the bank call computes them; the regular call routes them with weight 0). Copies of such a range to a device
// write zeros instead (ggml_moe_cache_resident_copy). Set once at model load; sorted and disjoint.
typedef struct { uintptr_t begin; uintptr_t end; } ggml_moe_bank_hole;
GGML_API void ggml_moe_bank_holes_set(const ggml_moe_bank_hole * holes, size_t n);
GGML_API const ggml_moe_bank_hole * ggml_moe_bank_holes(size_t * n);
GGML_API void ggml_moe_cache_resident_notify(bool created);

// Read barriers are independent of thread-local cache suspension.
GGML_API void ggml_moe_cache_host_restore(const void * data, size_t size);
GGML_API bool ggml_moe_cache_resident_copy(ggml_backend_t backend, struct ggml_tensor * dst, size_t offset, const void * host, size_t size);
GGML_API const void * ggml_moe_cache_resident_lookup(const void * data, size_t size, ggml_backend_dev_t device);

GGML_API void ggml_moe_cache_register(const struct ggml_moe_cache_api * api);
GGML_API void ggml_moe_cache_unregister(const void * owner);
// Returns a copy of the provider table registered for owner, zeroed if absent.
// The scheduler keeps this copy with its session so later registration changes
// cannot alter the session's callbacks.
GGML_API struct ggml_moe_cache_api ggml_moe_cache_get(const void * owner);
// Active provider table for the current thread: set by the scheduler while it
// executes a graph with a cache session; falls back to the first registered
// provider for direct CPU users.
GGML_API struct ggml_moe_cache_api ggml_moe_cache_active(void);
GGML_API int ggml_backend_sched_moe_cache_status(ggml_backend_sched_t sched, size_t * allocated_bytes);
GGML_API void ggml_backend_sched_set_moe_cache(
        ggml_backend_sched_t sched, enum ggml_moe_cache_mode mode, size_t budget_mib);
// The donor must outlive the borrower. Clear the donor before replacing its scheduler.
GGML_API bool ggml_backend_sched_set_moe_cache_donor(ggml_backend_sched_t sched, ggml_backend_sched_t donor);
// Frees the session and its VRAM pool until resume; false when there is none (or it is already suspended).
// Resume makes it again the way it was made; the new pool fills from the experts decode asks for.
GGML_API bool ggml_backend_sched_moe_cache_suspend(ggml_backend_sched_t sched);
GGML_API void ggml_backend_sched_moe_cache_resume(ggml_backend_sched_t sched);

// Expert keep policy (#215 lossless MTP draft, #217 lossy trunk map). For each CPU MUL_MAT_ID node of a weight named
// "blk.<L>...", routed rows at route rank >= keep(L) whose expert is not resident on the device (see `resident`) are
// left out: the row is not computed and its output is zero, so the expert contributes nothing. keep(L) is
// keep_per_layer[L] when L < n_layer, else keep_default; a negative keep keeps every expert. keep_default < 0 with
// n_layer == 0 turns the policy off (the default). Only nodes of at most 64 routed rows (decode, draft and verify
// widths) are affected. The scheduler copies the table and makes it active on the computing thread.
GGML_API void ggml_backend_sched_set_moe_expert_keep(
        ggml_backend_sched_t sched, int32_t keep_default, const int32_t * keep_per_layer, int32_t n_layer);
// keep(L) for the weight tensor name under the policy active on this thread; -1 = keep every expert.
GGML_API int32_t ggml_moe_cache_expert_keep(const char * tensor_name);

#ifdef __cplusplus
}
#endif
