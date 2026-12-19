#pragma once

// fork (ONEGRAPH, backlog #101): GPU-anchored MoE expert-cache lookup for small cards (experts in host RAM plus a VRAM
// expert cache). Off unless LLAMA_MOE_ONEGRAPH=1.
//
// Handshake, per MoE layer visit of a decode graph (ggml_moe_og_slots, CUDA only). The host worker makes no CUDA call:
// a CUDA call can block on a driver lock held by another host thread (lazy kernel loading, allocations) while the GPU
// waits for the worker, a deadlock. The worker only reads and writes pinned host memory; the GPU does the copies.
//   1. the GPU takes the next sequence number from a device counter (ctrl[0]), writes the visit's expert ids to record
//      seq % GGML_MOE_OG_RING of a ring in pinned, mapped host memory, then publishes rec.seq = seq (doorbell)
//   2. it looks the ids up in the device slot map; if every expert is resident it writes the slots and goes on at once
//      (the host worker still reads the record, for the LRU, without holding the GPU)
//   3. on a miss it sets rec.need and spins (volatile loads, %globaltimer) until rec.done == seq. The worker plans the
//      lookup, writes the copies (registered host expert bytes -> device bank slots) and the slot map changes into the
//      record and then stores rec.done = seq. A second kernel of the op does the copies over PCIe, applies the map
//      changes and writes the slots. Past the timeout the GPU stops waiting, stores the sequence number in
//      ring->error and writes slot 0 for a still-missing expert (never out of range); the host aborts on a set error
//      before the next step.
// No host synchronization of the compute stream is needed, so the decode graph keeps no split at the lookup.

#include <stdint.h>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_MOE_OG_PROTO_VERSION 2 // S5: bump whenever rec/ring/ctrl ABI changes; verified at ONEGRAPH init
#define GGML_MOE_OG_RING    64   // records in the ring
#define GGML_MOE_OG_MAX_IDS 64   // ids per record: 8 rows x 8 experts (decode and verify widths)
#define GGML_MOE_OG_MAX_COPY 192 // copies per record: 64 experts x 3 expert tensors
#define GGML_MOE_OG_MAX_UPD 256  // slot map changes per record: a fill and an eviction per expert

// op_params[5] modes of GGML_OP_MOE_OG_SLOTS
#define GGML_MOE_OG_MODE_SLOTS           0 // synchronous lookup + copy (legacy ONEGRAPH)
#define GGML_MOE_OG_MODE_PF_SUBMIT       1 // async speculative/tail-slot prefetch submit (legacy ONEGRAPH-PF)
#define GGML_MOE_OG_MODE_EXACT_BEGIN     2 // exact router-first miss copy: fork copy stream, plan + copy misses
#define GGML_MOE_OG_MODE_EXACT_WAIT      3 // exact router-first miss copy: join whole-expert ev_done & emit slots
#define GGML_MOE_OG_MODE_EXACT_WAIT_UP   4 // projection-pipelined (7.3): join ev_up_done before up/gate MUL_MAT_ID
#define GGML_MOE_OG_MODE_EXACT_WAIT_DOWN 5 // projection-pipelined (7.3): join ev_done before down MUL_MAT_ID
#define GGML_MOE_OG_MODE_EXACT_VERIFY    6 // verify-aware MTP multi-row lookup + temporary staging (Section 9)

// ggml_moe_og_rec.flags bits
#define GGML_MOE_OG_REC_VERIFY 1 // verify-aware admission: host may return temporary staging slots in out_slots[]

// op_params[8] flag bits for EXACT_BEGIN / EXACT_WAIT / EXACT_WAIT_UP / EXACT_WAIT_DOWN
#define GGML_MOE_OG_EXACT_FLAG_PROJ_PIPE    1 // projection-level pipelining (up/gate -> ev_up_done, down -> ev_done)
#define GGML_MOE_OG_EXACT_FLAG_SYNC_LOWERED 2 // Blocker #4: interval crossed a scheduler split -> synchronous main-stream execution

// Counters for exact router-first overlapped miss copy (LLAMA_NANO_EXACT_PF=1), stored in pinned mapped host memory.
// All fields are written by a single serialized GPU thread per layer visit (strictly ordered by ev_fork / ev_up_done / ev_done).
struct ggml_moe_og_exact_stats {
    uint64_t layers_begun;         // total MoE layer visits entered via EXACT_BEGIN
    uint64_t layers_all_hit;       // layer visits where all routed experts were already VRAM-resident
    uint64_t layers_with_miss;     // layer visits with >= 1 non-resident expert
    uint64_t cache_hits;           // distinct routed experts already resident in VRAM at EXACT_BEGIN
    uint64_t misses;               // distinct non-resident routed experts planned at EXACT_BEGIN
    uint64_t exact_hits;           // missing experts validated pre-clamp & physically copied before final WAIT
    uint64_t still_missing;        // missing experts unresolved (timeout or protocol error; 0 in healthy runs)
    uint64_t copied_experts;       // missing experts whose physical copy descriptors executed (== misses)
    uint64_t copied_descs;         // actual physical copy descriptors (bytes > 0) executed by k_moe_og_exact_copy
    uint64_t copied_bytes;         // actual physical bytes copied by k_moe_og_exact_copy (== misses * expert_bytes)
    uint64_t ready_before_wait;    // miss layers where t_arrive_dn >= t_cpdone (measured before cudaStreamWaitEvent)
    uint64_t waited_layers;        // miss layers where t_arrive_dn < t_cpdone (main stream actually stalled)
    uint64_t up_ready_before_wait; // projection-pipelined miss layers where t_arrive_up >= t_up_done
    uint64_t up_waited_layers;     // projection-pipelined miss layers where t_arrive_up < t_up_done
    uint64_t plan_wait_ns;         // GPU ns spent waiting for host LRU plan on exact copy stream
    uint64_t copy_ns;              // GPU ns spent copying missing experts on exact copy stream
    uint64_t overlap_window_ns;    // GPU ns from EXACT_BEGIN to pre-wait arrival (t_arrive_dn - t_begin)
    uint64_t wait_stall_ns;        // GPU ns actually stalled at final cudaStreamWaitEvent (t_join - t_arrive_dn)
    uint64_t up_wait_stall_ns;     // GPU ns actually stalled at WAIT_UP cudaStreamWaitEvent (t_join_up - t_arrive_up)
    uint64_t errors;               // timeout or protocol errors (0 in healthy runs)
};

// Async layer-ahead expert prefetch (non-blocking copy stream, ping-pong bank tail slots)
#define GGML_MOE_OG_PF_RING       64
#define GGML_MOE_OG_PF_MAX_K      16
#define GGML_MOE_OG_PF_SETS       4
#define GGML_MOE_OG_PF_MAX_T      4
#define GGML_MOE_OG_PF_MAX_LAYERS 128

struct ggml_moe_og_pf_rec {
    uint64_t seq;
    uint64_t stamp;
    int32_t  layer;
    int32_t  n_cold;
    int32_t  experts[GGML_MOE_OG_PF_MAX_K];
};

struct ggml_moe_og_pf_layer {
    int32_t  n_tensors;
    int32_t  pf_base;
    int32_t  k_pf;
    int32_t  n_expert;
    uint64_t host_base[GGML_MOE_OG_PF_MAX_T];
    uint64_t host_stride[GGML_MOE_OG_PF_MAX_T];
    uint64_t bank_base[GGML_MOE_OG_PF_MAX_T];
    uint64_t bank_stride[GGML_MOE_OG_PF_MAX_T];
    uint64_t copy_bytes[GGML_MOE_OG_PF_MAX_T];
};

struct ggml_moe_og_pf_ring {
    uint64_t last;               // last prefetch seq published by GPU
    uint64_t entered_layer;      // (stamp << 16) | layer set by k_moe_og_publish on entry
    uint64_t d_tags_ptr;         // device uint64_t[GGML_MOE_OG_PF_SETS * GGML_MOE_OG_PF_MAX_K]
    uint64_t d_stamp_ptr;        // device uint64_t[GGML_MOE_OG_PF_MAX_LAYERS]
    uint64_t pause_req;          // host -> pf_worker: pause before bank resize/suspend
    uint64_t paused;             // pf_worker -> host: 1 when pf_stream drained, tags cleared, and parked
    uint64_t stop_req;           // host -> pf_worker: stop & free CUDA stream
    uint64_t stopped;            // pf_worker -> host: 1 when exited
    uint64_t enabled;            // 1 when async prefetch is active (atomic/volatile u64)
    uint64_t worker_started;     // 1 once pf_worker thread has been launched
    int32_t  k_pf;               // max top-K candidates considered (<= GGML_MOE_OG_PF_MAX_K)
    int32_t  budget;             // max cold experts copied per layer & slots per ping-pong set
    int32_t  n_layers;
    int32_t  pad0;
    // counters (host-visible mapped memory)
    uint64_t stat_submitted;
    uint64_t stat_copied_experts;
    uint64_t stat_copied_bytes;
    uint64_t stat_aborted_late;
    uint64_t stat_hits;
    uint64_t stat_demand_misses;
    uint64_t stat_errors;
    uint64_t stat_pad;
    struct ggml_moe_og_pf_layer layers[GGML_MOE_OG_PF_MAX_LAYERS];
    struct ggml_moe_og_pf_rec   rec[GGML_MOE_OG_PF_RING];
};

struct ggml_moe_og_copy {
    uint64_t src;       // device address of registered host memory
    uint64_t dst;       // device address in a bank
    uint64_t bytes;
};

// one doorbell record (written by the GPU, read by the host worker)
struct ggml_moe_og_rec {
    uint64_t seq;       // published last; 0 = never written
    int32_t  layer;     // layer visit the record belongs to (the op's layer parameter)
    int32_t  n_ids;
    int32_t  n_used;    // experts per token
    int32_t  need;      // 1 = the GPU found a miss and waits for done == seq
    int32_t  row;       // slot map row (canonical layer index)
    int32_t  n_slots;   // cached slots for this layer group
    int32_t  ids[GGML_MOE_OG_MAX_IDS];
    int32_t  flags;        // GGML_MOE_OG_REC_* request flags (0 for legacy/N=1)
    int32_t  n_guaranteed; // B5/S2: guaranteed committed prefix rows [0..n_guaranteed) for verify batches
    // response (host), valid once done == seq
    uint64_t done;
    int32_t  n_copy;
    int32_t  n_upd;
    struct ggml_moe_og_copy copy[GGML_MOE_OG_MAX_COPY];
    int32_t  upd[GGML_MOE_OG_MAX_UPD][2]; // {map index row*n_expert + expert, new slot}
    int32_t  has_out_slots;               // 1 = GPU reads resolved slots directly from out_slots[] (allows vstage >= n_slots)
    int32_t  pad_resp;
    int32_t  out_slots[GGML_MOE_OG_MAX_IDS];
};

struct ggml_moe_og_ring {
    uint64_t error;     // first sequence number that timed out (GPU) or broke the protocol (host); 0 = none
    uint64_t last;      // last sequence number the GPU published
    uint64_t pf_ring_ptr;     // optional ggml_moe_og_pf_ring * for async layer-ahead prefetch (0 = off)
    uint64_t exact_stats_ptr; // optional device alias of ggml_moe_og_exact_stats (0 = off)
    uint64_t vstage_slots;    // temporary verify staging slots above n_slots (0 = off)
    uint64_t pad[3];
    struct ggml_moe_og_rec rec[GGML_MOE_OG_RING];
};

// ctrl tensor (device memory, at least GGML_MOE_OG_CTRL_BYTES), u64 words written by the GPU:
//   [0] sequence counter, [1] current lookup seq, [2] state (0 all hits, 1 served miss, 2 error/timeout),
//   [3] legacy PF seq, [4] legacy PF stamp / exact-PF t_up_done, [5] exact-PF t_begin, [6] exact-PF t_copy/t_cpdone,
//   [7] exact-PF (n_misses_u | cta_done<<32), [8] exact-PF pre-clamp unresolved count,
//   [9] exact-PF t_arrive_up, [10] exact-PF t_arrive_dn, [11] exact-PF copied_descs_layer, [12] exact-PF copied_bytes_layer,
//   [13] exact-PF (up_covered_experts | dn_covered_experts<<32), [14] exact-PF exp_up_bytes, [15] exact-PF exp_dn_bytes
#define GGML_MOE_OG_CTRL_BYTES 128

// Host-side atomics on the ring words: release store, acquire load, acquire fence, and set-if-zero (seq_cst).
#if defined(_MSC_VER) && !defined(__clang__)
// MSVC has no __atomic_* builtins. The loads must not write (the GPU owns seq / last), so no _Interlocked* here.
// x86 / x64 (TSO): an aligned volatile u64 access is a release store / acquire load and the fence is a no-op
// (what GCC emits for the builtins below; a 64-bit build is assumed for the u64 to be one access).
// ARM64: __iso_volatile_* with a full barrier on the acquire / release side.
#include <intrin.h>
static inline void ggml_moe_og_set_if_zero(volatile uint64_t * p, uint64_t v) {
    _InterlockedCompareExchange64((volatile __int64 *) p, (__int64) v, 0);
}
#if defined(_M_ARM64) || defined(_M_ARM64EC)
static inline void ggml_moe_og_store_rel(volatile uint64_t * p, uint64_t v) {
    __dmb(_ARM64_BARRIER_ISH);
    __iso_volatile_store64((volatile __int64 *) p, (__int64) v);
}
static inline uint64_t ggml_moe_og_load_acq(const volatile uint64_t * p) {
    const uint64_t v = (uint64_t) __iso_volatile_load64((const volatile __int64 *) p);
    __dmb(_ARM64_BARRIER_ISH);
    return v;
}
static inline void ggml_moe_og_fence_acq(void) {
    __dmb(_ARM64_BARRIER_ISH);
}
#else
static inline void ggml_moe_og_store_rel(volatile uint64_t * p, uint64_t v) {
    *p = v;
}
static inline uint64_t ggml_moe_og_load_acq(const volatile uint64_t * p) {
    return *p;
}
static inline void ggml_moe_og_fence_acq(void) {
}
#endif
#else
static inline void ggml_moe_og_store_rel(volatile uint64_t * p, uint64_t v) {
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
}
static inline uint64_t ggml_moe_og_load_acq(const volatile uint64_t * p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}
static inline void ggml_moe_og_fence_acq(void) {
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
}
static inline void ggml_moe_og_set_if_zero(volatile uint64_t * p, uint64_t v) {
    uint64_t zero = 0;
    __atomic_compare_exchange_n(p, &zero, v, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
}
#endif

// Host side: answer record `rec` (the response fields must be written first)
static inline void ggml_moe_og_answer(volatile struct ggml_moe_og_rec * rec, uint64_t seq) {
    ggml_moe_og_store_rel(&rec->done, seq);
}

// Host side: copy the record with sequence number `next` (or a newer one if the reader fell behind) into *out.
// Returns its sequence number, or 0 if it is not published yet. Seqlock style: the copy is retried if the GPU
// rewrote the record meanwhile.
static inline uint64_t ggml_moe_og_poll(const volatile struct ggml_moe_og_ring * ring, uint64_t next, struct ggml_moe_og_rec * out) {
    const volatile struct ggml_moe_og_rec * rec = &ring->rec[next % GGML_MOE_OG_RING];
    for (int tries = 0; tries < 4; ++tries) {
        const uint64_t s = ggml_moe_og_load_acq(&rec->seq);
        if (s < next) {
            // the reader may have fallen a whole ring behind: the newest record is ring->last
            const uint64_t last = ggml_moe_og_load_acq(&ring->last);
            if (last >= next + GGML_MOE_OG_RING) {
                next = last;
                rec  = &ring->rec[next % GGML_MOE_OG_RING];
                continue;
            }
            return 0;
        }
        out->layer   = rec->layer;
        out->n_ids   = rec->n_ids;
        out->n_used  = rec->n_used;
        out->need    = rec->need;
        out->row     = rec->row;
        out->n_slots      = rec->n_slots;
        out->flags        = rec->flags;
        out->n_guaranteed = rec->n_guaranteed;
        const int n = out->n_ids < 0 ? 0 : out->n_ids > GGML_MOE_OG_MAX_IDS ? GGML_MOE_OG_MAX_IDS : out->n_ids;
        for (int i = 0; i < n; ++i) {
            out->ids[i] = rec->ids[i];
        }
        ggml_moe_og_fence_acq();
        if (ggml_moe_og_load_acq(&rec->seq) == s) {
            out->seq = s;
            return s;
        }
    }
    return 0;
}

static inline uint64_t ggml_moe_og_pf_poll(const volatile struct ggml_moe_og_pf_ring * pf, uint64_t next, struct ggml_moe_og_pf_rec * out) {
    const volatile struct ggml_moe_og_pf_rec * rec = &pf->rec[next % GGML_MOE_OG_PF_RING];
    for (int tries = 0; tries < 4; ++tries) {
        const uint64_t s = ggml_moe_og_load_acq(&rec->seq);
        if (s < next) {
            const uint64_t last = ggml_moe_og_load_acq(&pf->last);
            if (last >= next + GGML_MOE_OG_PF_RING) {
                next = last;
                rec  = &pf->rec[next % GGML_MOE_OG_PF_RING];
                continue;
            }
            return 0;
        }
        out->stamp  = rec->stamp;
        out->layer  = rec->layer;
        out->n_cold = rec->n_cold;
        const int n = out->n_cold < 0 ? 0 : out->n_cold > GGML_MOE_OG_PF_MAX_K ? GGML_MOE_OG_PF_MAX_K : out->n_cold;
        for (int i = 0; i < n; ++i) {
            out->experts[i] = rec->experts[i];
        }
        ggml_moe_og_fence_acq();
        if (ggml_moe_og_load_acq(&rec->seq) == s) {
            out->seq = s;
            return s;
        }
    }
    return 0;
}

#ifdef __cplusplus
}
#endif
