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

#include <stddef.h>
#include <stdint.h>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_MOE_OG_EARLY   7    // slots mode with a delayed reshape that also keeps the route IDs live (modes 0-6 are GGML_MOE_OG_MODE_*)
#define GGML_MOE_OG_MODE_CPU_JOIN 8 // ONEGRAPH CPU-split join: splice host-computed cold-expert outputs into GPU down output
// Older clients never checked the record stride, so they must not find the unversioned registration entry point.
#define GGML_MOE_OG_HOST_ALIAS       "ggml_backend_cuda_moe_og_host_alias_v4"
#define GGML_MOE_OG_PROTO_VERSION    4 // S5/B8: bump whenever rec/ring/ext/ctrl ABI changes; verified bidirectionally at init
#define GGML_MOE_OG_PROTO_TAG_V2     0x4f47455856320004ULL // written into ring->proto_tag & ext->proto_tag when exact-PF v2 is active
#define GGML_MOE_OG_RING    64   // records in the ring
#define GGML_MOE_OG_MAX_IDS 64   // regular lookup and prefetch limit
#define GGML_MOE_OG_RECORD_IDS 80 // fork: Nano verify, 8 rows x 10 routes with two expert tensors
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

// ggml_moe_og_rec_ext.flags bits
#define GGML_MOE_OG_REC_VERIFY 1 // verify-aware admission: host may return temporary staging slots in out_slots[]
#define GGML_MOE_OG_REC_EXACT  2 // exact router-first miss copy (EXACT_BEGIN): distinguishes exact execution from legacy ONEGRAPH
#define GGML_MOE_OG_REC_REPLAY 4 // Blocker #6: checkpoint replay (rows [0..n_skip_prefix) never credited; accepted rows replayed sequentially)

// op_params[8] flag bits for EXACT_BEGIN / EXACT_WAIT / EXACT_WAIT_UP / EXACT_WAIT_DOWN
#define GGML_MOE_OG_EXACT_FLAG_PROJ_PIPE    1 // projection-level pipelining (up/gate -> ev_up_done, down -> ev_done)
#define GGML_MOE_OG_EXACT_FLAG_SYNC_LOWERED 2 // Blocker #4: interval crossed a scheduler split -> synchronous main-stream execution

// op_params[12] packing for optional joint 2-bucket OG_SKIP (leader = bucket 0, follower = bucket 1)
#define GGML_MOE_OG_SKIP_MODE_SINGLE   0
#define GGML_MOE_OG_SKIP_MODE_LEADER   1
#define GGML_MOE_OG_SKIP_MODE_FOLLOWER 2
#define GGML_MOE_OG_SKIP_MODE_MASK     0x3u

#if defined(__CUDACC__)
#define GGML_MOE_OG_HD __host__ __device__
#else
#define GGML_MOE_OG_HD
#endif

static inline GGML_MOE_OG_HD int32_t ggml_moe_og_skip_pack_joint(int mode, int32_t partner_row, int32_t partner_layer) {
    const uint32_t w = ((uint32_t) mode & GGML_MOE_OG_SKIP_MODE_MASK) |
                       (((uint32_t) partner_row & 0x3FFFu) << 2) |
                       (((uint32_t) partner_layer & 0xFFFFu) << 16);
    return (int32_t) w;
}

static inline GGML_MOE_OG_HD int ggml_moe_og_skip_joint_mode(int32_t word) {
    return (int) ((uint32_t) word & GGML_MOE_OG_SKIP_MODE_MASK);
}

static inline GGML_MOE_OG_HD int32_t ggml_moe_og_skip_partner_row(int32_t word) {
    return (int32_t) (((uint32_t) word >> 2) & 0x3FFFu);
}

static inline GGML_MOE_OG_HD int32_t ggml_moe_og_skip_partner_layer(int32_t word) {
    return (int32_t) (((uint32_t) word >> 16) & 0xFFFFu);
}

// op_params[9] metadata encoding for GGML_MOE_OG_MODE_EXACT_VERIFY (shared dispatch predicate)
#define GGML_MOE_OG_VERIFY_META_SKIP_MASK   0x0000FFFF
#define GGML_MOE_OG_VERIFY_META_REPLAY_BIT  0x00010000
#define GGML_MOE_OG_VERIFY_META_VALID_MASK  (GGML_MOE_OG_VERIFY_META_SKIP_MASK | GGML_MOE_OG_VERIFY_META_REPLAY_BIT)

static inline int32_t ggml_moe_og_verify_pack_meta(int32_t n_skip_prefix, int is_replay) {
    return (n_skip_prefix & GGML_MOE_OG_VERIFY_META_SKIP_MASK) |
           (is_replay ? GGML_MOE_OG_VERIFY_META_REPLAY_BIT : 0);
}

static inline int ggml_moe_og_verify_shape_valid(
        int64_t n_rows,
        int32_t n_guaranteed,
        int32_t replay_meta) {
    if ((replay_meta & ~GGML_MOE_OG_VERIFY_META_VALID_MASK) != 0) {
        return 0;
    }
    const int32_t n_skip    = replay_meta & GGML_MOE_OG_VERIFY_META_SKIP_MASK;
    const int     is_replay = (replay_meta & GGML_MOE_OG_VERIFY_META_REPLAY_BIT) != 0;
    if (n_rows < 2 || n_rows > GGML_MOE_OG_MAX_IDS || n_guaranteed < 1) {
        return 0;
    }
    const int64_t sum = (int64_t) n_skip + (int64_t) n_guaranteed;
    return is_replay ? (sum == n_rows) : (sum < n_rows);
}

// Counters for exact router-first overlapped miss copy (LLAMA_NANO_EXACT_PF=1), stored in device VRAM
// (read back once at teardown; zero per-layer PCIe traffic or system fences). Optional timing & arrival
// counters are gated behind LLAMA_NANO_EXACT_PF_PROFILE=1 (default off, avoiding 56 arrival markers/tok).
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

static inline int ggml_moe_og_exact_layer_fits(int64_t rows, int32_t layer) {
    return rows > 0 && rows <= GGML_MOE_OG_PF_MAX_LAYERS && layer >= 0 && layer < GGML_MOE_OG_PF_MAX_LAYERS;
}

// Rotate across consecutive layers and across every fourth layer.
static inline int ggml_moe_og_pf_set(int layer) {
    return (layer ^ (layer >> 2)) & (GGML_MOE_OG_PF_SETS - 1);
}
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
    int32_t  set;
    int32_t  tail;               // first cache row sharing this bank group and set
    uint64_t host_base[GGML_MOE_OG_PF_MAX_T];
    uint64_t host_stride[GGML_MOE_OG_PF_MAX_T];
    uint64_t bank_base[GGML_MOE_OG_PF_MAX_T];
    uint64_t bank_stride[GGML_MOE_OG_PF_MAX_T];
    uint64_t copy_bytes[GGML_MOE_OG_PF_MAX_T];
};

struct ggml_moe_og_pf_ring {
    uint64_t last;               // last prefetch seq published by GPU
    uint64_t entered_layer;      // (stamp << 16) | layer set by k_moe_og_publish on entry
    uint64_t d_tags_ptr;         // device uint64_t[GGML_MOE_OG_PF_MAX_LAYERS * GGML_MOE_OG_PF_MAX_K]
    uint64_t d_stamp_ptr;        // device owner (stamp << 16) | layer per tail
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
    uint64_t stat_remapped;      // records submitted with a split-bank map
    uint64_t stat_submitted;
    uint64_t stat_copied_experts;
    uint64_t stat_copied_bytes;
    uint64_t stat_aborted_late;
    uint64_t stat_hits;
    uint64_t stat_demand_misses;
    uint64_t stat_errors;
    uint64_t stat_used_copies; // distinct tail slots hit, including only one hit per slot for multi-token batches
    // Idle-window preemptible prefetch controls & telemetry (LLAMA_MOE_IDLE_PREFETCH=1, default 0/OFF).
    // ABI note: extending ggml_moe_og_pf_ring changes its layout relative to older builds (requires matching
    // llama/ggml-cuda binaries; GGML_MOE_OG_PROTO_VERSION is intentionally unchanged while exact-PF ABI is frozen).
    uint64_t idle_mode;          // 1 = idle-window chunked preemptible prefetch; 0 = legacy
    uint64_t idle_chunk_bytes;   // H2D chunk size in bytes (default 524288 = 512 KiB)
    uint64_t demand_doorbell;    // monotonic seq written by GPU on k_moe_og_publish entry (immediate halt signal)
    uint64_t demand_done_seq;    // monotonic seq written by GPU after k_moe_og_apply completes (opens idle window)
    uint64_t stat_idle_issued;
    uint64_t stat_idle_preempted;
    uint64_t stat_idle_chunks;
    uint64_t stat_idle_aborted_chunks;
    struct ggml_moe_og_pf_layer layers[GGML_MOE_OG_PF_MAX_LAYERS];
    struct ggml_moe_og_pf_rec   rec[GGML_MOE_OG_PF_RING];
};

struct ggml_moe_og_copy {
    uint64_t src;       // device address of registered host memory
    uint64_t dst;       // device address in a bank
    uint64_t bytes;
};

// one doorbell record (written by the GPU, read by the host worker).
struct ggml_moe_og_rec {
    uint64_t seq;       // published last; 0 = never written
    int32_t  layer;     // layer visit the record belongs to (the op's layer parameter)
    int32_t  n_ids;
    int32_t  n_used;    // experts per token
    int32_t  need;      // 1 = the GPU found a miss and waits for done == seq
    int32_t  row;       // slot map row (canonical layer index)
    int32_t  n_slots;   // cached slots for this layer group
    int32_t  ids[GGML_MOE_OG_RECORD_IDS];
    // response (host), valid once done == seq
    uint64_t done;
    int32_t  n_copy;
    int32_t  n_upd;
    struct ggml_moe_og_copy copy[GGML_MOE_OG_MAX_COPY];
    int32_t  upd[GGML_MOE_OG_MAX_UPD][2]; // {map index row*n_expert + expert, new slot}
};

// Optional exact-PF / verify sidecar extension (allocated ONLY when exact-PF v2 is enabled via host_alias_v2).
// Kept out-of-line from ggml_moe_og_rec so the exact-PF sidecar never changes the base record stride.
struct ggml_moe_og_rec_ext {
    int32_t  flags;         // GGML_MOE_OG_REC_* request flags (0 for N=1 / legacy)
    int32_t  n_guaranteed;  // B5/S2: guaranteed committed prefix rows [n_skip_prefix..n_skip_prefix+n_guaranteed)
    int32_t  has_out_slots; // response (host): 1 = GPU reads resolved slots from out_slots[] (allows vstage >= n_slots)
    int32_t  n_skip_prefix; // Blocker #6: already-accounted leading replay prefix rows [0..n_skip_prefix)
    int32_t  out_slots[GGML_MOE_OG_MAX_IDS];
};

// Per-layer trusted source & bank-group metadata written at init/resize/resume (never per-request).
// Indexed by layer [0..GGML_MOE_OG_PF_MAX_LAYERS), with bank index k matching op->src[3+k] (0=down, 1=up, 2=gate).
#define GGML_MOE_OG_EXACT_SRC_NONE   0u // fail-closed: unconfigured or unmapped source rejected
#define GGML_MOE_OG_EXACT_SRC_DIRECT 1u // require copy.src == host_base[k] + expert * host_stride[k]
#define GGML_MOE_OG_EXACT_SRC_RAM    2u // RAM-tier: host pre-validates exact resident/staged source

struct ggml_moe_og_exact_layer_meta {
    uint64_t group_row_mask[2]; // 128-bit mask of canonical map rows sharing this layer's bank group (0 => all rows)
    uint64_t host_base[3];      // device-aliased host expert base matching op->src[3+k] (0=down, 1=up, 2=gate)
    uint64_t host_stride[3];    // bytes per expert in host tensor (w->nb[2])
    uint32_t src_mode[3];       // GGML_MOE_OG_EXACT_SRC_*
    uint32_t pad0;
};

// Independent resolver results in first-occurrence miss order, indexed by bank as in layer_meta.
struct ggml_moe_og_ram_sources {
    uint64_t seq;
    uint64_t src[GGML_MOE_OG_MAX_IDS][3];
};

struct ggml_moe_og_exact_ext {
    uint64_t proto_tag;    // GGML_MOE_OG_PROTO_TAG_V2
    uint64_t vstage_slots; // temporary verify staging slots above n_slots (0 = verify off)
    uint64_t pad[6];
    struct ggml_moe_og_rec_ext          rec[GGML_MOE_OG_RING];
    struct ggml_moe_og_exact_layer_meta layers[GGML_MOE_OG_PF_MAX_LAYERS];
    struct ggml_moe_og_ram_sources      ram[GGML_MOE_OG_RING];
};

// Optional ONEGRAPH CPU-split sidecar ring (allocated only when GGML_MOE_CPU_SPLIT=1).
// Lives in mapped pinned host memory; its device alias is stored in ggml_moe_og_ring::cs_ring_ptr (replacing pad[0],
// keeping ggml_moe_og_ring layout and size unchanged).
#define GGML_MOE_OG_CS_RING        16
#define GGML_MOE_OG_CS_MAX_TOKENS  8
#define GGML_MOE_OG_CS_MAX_EXPERTS 32
#define GGML_MOE_OG_CS_MAX_ROUTES  GGML_MOE_OG_RECORD_IDS
#define GGML_MOE_OG_CS_MAX_EMBD    1024

struct ggml_moe_og_cs_slot {
    uint64_t seq;                                    // lookup seq that owns this slot
    uint64_t done;                                   // set to seq by host CPU pool after out[] + fence
    uint64_t busy_ns;                                // host pool compute time for this job
    uint64_t pad_hdr[5];                             // 64B cache-line padding
    int32_t  n_route;                                // number of CPU-computed routes in this job
    int32_t  n_tokens;                               // T (1..8)
    int32_t  n_embd;                                 // K1 (e.g. 768)
    int32_t  pad0;
    int8_t   route_to_cpu[GGML_MOE_OG_CS_MAX_ROUTES]; // route q -> CPU output index [0..n_route-1], or -1 (GPU)
    uint8_t  pad_map[48];
    float    x[GGML_MOE_OG_CS_MAX_TOKENS * GGML_MOE_OG_CS_MAX_EMBD];    // GPU -> host: latent inputs [T, K1]
    float    out[GGML_MOE_OG_CS_MAX_ROUTES * GGML_MOE_OG_CS_MAX_EMBD];  // host -> GPU: down outputs [n_route, K1]
};

struct ggml_moe_og_cs_ring {
    uint64_t d_layer_seq_ptr;  // device uint64_t[GGML_MOE_OG_PF_MAX_LAYERS]: active seq per cache layer (0 = no CPU work)
    uint64_t gpu_wait_ns;      // cumulative GPU spin wait in k_moe_og_cpu_join
    uint64_t gpu_joins;        // number of joins that had >= 1 CPU route
    uint64_t gpu_timeouts;     // number of 2s join timeouts (must be 0)
    int32_t  timeout_abort;    // 1 = __trap() on timeout
    int32_t  enabled;          // 1 = active
    int32_t  min_misses;       // minimum missed routes in lookup before GPU copies x_latent to host (default 2 with early demand)
    int32_t  pad_mm;
    uint64_t pad[2];
    struct ggml_moe_og_cs_slot slot[GGML_MOE_OG_CS_RING];
};

struct ggml_moe_og_ring {
    uint64_t error;           // first sequence number that timed out (GPU) or broke the protocol (host); 0 = none
    uint64_t last;            // last sequence number the GPU published
    uint64_t pf_ring_ptr;     // optional ggml_moe_og_pf_ring * for async layer-ahead prefetch (0 = off)
    uint64_t exact_stats_ptr; // optional device ptr to ggml_moe_og_exact_stats (0 in legacy)
    uint64_t exact_ext_ptr;   // optional device alias of ggml_moe_og_exact_ext (0 in legacy)
    uint64_t proto_tag;       // GGML_MOE_OG_PROTO_TAG_V2 when registered via host_alias_v2 (0 in legacy)
    uint64_t cs_ring_ptr;     // optional device alias of ggml_moe_og_cs_ring (0 when GGML_MOE_CPU_SPLIT=0)
    uint64_t n_skip_dropped;  // cumulative routes dropped by OG_SKIP (separate from cross-bucket -1 masks)
    struct ggml_moe_og_rec rec[GGML_MOE_OG_RING];
};

// ctrl tensor (device memory):
//   Legacy modes 0..1 require at least GGML_MOE_OG_CTRL_BYTES (64 B = 8 x u64):
//     [0] sequence counter, [1] current lookup seq, [2] state (0 all hits, 1 served miss, 2 error/timeout),
//     [3] legacy PF seq, [4] legacy PF stamp
//   Exact-PF modes 2..6 require at least GGML_MOE_OG_CTRL_BYTES_EXACT (192 B = 24 x u64):
//     Immutable after ev_up_done (written only by plan / copy(phase=0); read by WAIT_UP, copy(phase=1), finish):
//       [1] seq, [3] up_verdict (0=all_hit, 1=up_ok, 2=fail), [4] t_up_done, [5] t_begin,
//       [7] n_miss_l (pure u64 count), [8] n_bad_plan, [13] up_cov (pure u64), [14] exp_up_bytes, [15] exp_dn_bytes.
//     Plan state [2]: written by plan (0/1/2), read by copy(p0/p1), finalized on failure by finish AFTER ev_done;
//       NEVER read by WAIT_UP and NEVER written by copy(p0/p1).
//     Phase-0 / whole-expert CTA counter [16]: zeroed by plan, incremented ONLY by copy(phase=0 or -1).
//     Phase-1 (down) exclusive storage (written ONLY by copy(phase=1) after ev_up_done; NEVER touched by WAIT_UP;
//       read by finish ONLY after ev_done):
//       [6] t_copy_start/t_cpdone, [11] copied_descs_layer, [12] copied_bytes_layer,
//       [17] cta_done_p1, [18] dn_verdict (0=all_hit, 1=dn_ok, 2=fail), [19] dn_cov (pure u64).
//     Main-stream-only profiling timestamps (NEVER accessed by copy stream):
//       [9] t_arrive_up, [10] t_arrive_dn, [20] t_join_up.
#define GGML_MOE_OG_CTRL_BYTES       64
#define GGML_MOE_OG_CTRL_BYTES_EXACT 192

#define GGML_MOE_OG_CTRL_SEQ_CTR      0
#define GGML_MOE_OG_CTRL_SEQ          1
#define GGML_MOE_OG_CTRL_STATE        2
#define GGML_MOE_OG_CTRL_UP_VERDICT   3
#define GGML_MOE_OG_CTRL_T_UP_DONE    4
#define GGML_MOE_OG_CTRL_T_BEGIN      5
#define GGML_MOE_OG_CTRL_T_CPDONE     6
#define GGML_MOE_OG_CTRL_N_MISS       7
#define GGML_MOE_OG_CTRL_N_BAD_PLAN   8
#define GGML_MOE_OG_CTRL_T_ARRIVE_UP  9
#define GGML_MOE_OG_CTRL_T_ARRIVE_DN 10
#define GGML_MOE_OG_CTRL_DESCS       11
#define GGML_MOE_OG_CTRL_BYTES_CP    12
#define GGML_MOE_OG_CTRL_UP_COV      13
#define GGML_MOE_OG_CTRL_EXP_UP      14
#define GGML_MOE_OG_CTRL_EXP_DN      15
#define GGML_MOE_OG_CTRL_CTA_P0      16
#define GGML_MOE_OG_CTRL_CTA_P1      17
#define GGML_MOE_OG_CTRL_DN_VERDICT  18
#define GGML_MOE_OG_CTRL_DN_COV      19
#define GGML_MOE_OG_CTRL_T_JOIN_UP   20

// Bitmasks of ctrl[] word indices accessed concurrently after ev_up_done (must have zero R/W or W/W overlap).
#define GGML_MOE_OG_CTRL_MASK_WAIT_UP_R ( \
        (1ULL << GGML_MOE_OG_CTRL_SEQ) | \
        (1ULL << GGML_MOE_OG_CTRL_UP_VERDICT) | \
        (1ULL << GGML_MOE_OG_CTRL_N_MISS) | \
        (1ULL << GGML_MOE_OG_CTRL_N_BAD_PLAN) | \
        (1ULL << GGML_MOE_OG_CTRL_UP_COV))
#define GGML_MOE_OG_CTRL_MASK_WAIT_UP_W ( \
        (1ULL << GGML_MOE_OG_CTRL_T_JOIN_UP))
#define GGML_MOE_OG_CTRL_MASK_COPY_P1_R ( \
        (1ULL << GGML_MOE_OG_CTRL_SEQ) | \
        (1ULL << GGML_MOE_OG_CTRL_STATE) | \
        (1ULL << GGML_MOE_OG_CTRL_UP_VERDICT) | \
        (1ULL << GGML_MOE_OG_CTRL_T_CPDONE) | \
        (1ULL << GGML_MOE_OG_CTRL_N_MISS) | \
        (1ULL << GGML_MOE_OG_CTRL_DESCS) | \
        (1ULL << GGML_MOE_OG_CTRL_BYTES_CP) | \
        (1ULL << GGML_MOE_OG_CTRL_UP_COV) | \
        (1ULL << GGML_MOE_OG_CTRL_EXP_DN))
#define GGML_MOE_OG_CTRL_MASK_COPY_P1_W ( \
        (1ULL << GGML_MOE_OG_CTRL_T_CPDONE) | \
        (1ULL << GGML_MOE_OG_CTRL_DESCS) | \
        (1ULL << GGML_MOE_OG_CTRL_BYTES_CP) | \
        (1ULL << GGML_MOE_OG_CTRL_CTA_P1) | \
        (1ULL << GGML_MOE_OG_CTRL_DN_VERDICT) | \
        (1ULL << GGML_MOE_OG_CTRL_DN_COV))

#if defined(__cplusplus)
static_assert(sizeof(struct ggml_moe_og_rec)       == 7024,   "ggml_moe_og_rec wire stride (80 route IDs, protocol 4)");
static_assert(offsetof(struct ggml_moe_og_rec, done) == 352,  "ggml_moe_og_rec::done offset (80 route IDs, protocol 4)");
static_assert(sizeof(struct ggml_moe_og_ring)      == 449600, "ggml_moe_og_ring wire size (80 route IDs, protocol 4)");
static_assert(sizeof(struct ggml_moe_og_rec_ext)          == 272,    "ggml_moe_og_rec_ext ABI size check");
static_assert(sizeof(struct ggml_moe_og_exact_layer_meta) == 80,     "ggml_moe_og_exact_layer_meta ABI size check");
static_assert(sizeof(struct ggml_moe_og_exact_ext)        == 126528,  "ggml_moe_og_exact_ext ABI size check");
static_assert(GGML_MOE_OG_CTRL_BYTES               == 64,     "legacy ctrl size must remain 64 B");
static_assert(GGML_MOE_OG_CTRL_BYTES_EXACT         == 192,    "exact-PF ctrl size must be 192 B");
static_assert((GGML_MOE_OG_CTRL_MASK_WAIT_UP_W & (GGML_MOE_OG_CTRL_MASK_COPY_P1_R | GGML_MOE_OG_CTRL_MASK_COPY_P1_W)) == 0ULL,
        "WAIT_UP writes must be disjoint from concurrent copy(phase=1) accesses");
static_assert((GGML_MOE_OG_CTRL_MASK_COPY_P1_W & (GGML_MOE_OG_CTRL_MASK_WAIT_UP_R | GGML_MOE_OG_CTRL_MASK_WAIT_UP_W)) == 0ULL,
        "copy(phase=1) writes must be disjoint from concurrent WAIT_UP accesses");
#endif

static inline int ggml_moe_og_proto_compatible(uint32_t version, size_t rec_size, size_t ring_size, size_t ctrl_bytes) {
    return version == GGML_MOE_OG_PROTO_VERSION && rec_size == sizeof(struct ggml_moe_og_rec) &&
           ring_size == sizeof(struct ggml_moe_og_ring) && ctrl_bytes == GGML_MOE_OG_CTRL_BYTES;
}

static inline int ggml_moe_og_proto_v2_compatible(
        uint32_t version,
        size_t   rec_size,
        size_t   ring_size,
        size_t   ext_size,
        size_t   ctrl_bytes_legacy,
        size_t   ctrl_bytes_exact) {
    return ggml_moe_og_proto_compatible(version, rec_size, ring_size, ctrl_bytes_legacy) &&
           ext_size == sizeof(struct ggml_moe_og_exact_ext) &&
           ctrl_bytes_exact  == GGML_MOE_OG_CTRL_BYTES_EXACT;
}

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
        out->n_slots = rec->n_slots;
        const int n = out->n_ids < 0 ? 0 : out->n_ids > GGML_MOE_OG_RECORD_IDS ? GGML_MOE_OG_RECORD_IDS : out->n_ids;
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

// Host side: seqlock poll reading base record plus optional exact-PF extension sidecar (if ext != NULL).
static inline uint64_t ggml_moe_og_poll_ext(
        const volatile struct ggml_moe_og_ring      * ring,
        const volatile struct ggml_moe_og_exact_ext * ext,
        uint64_t                                      next,
        struct ggml_moe_og_rec                      * out,
        struct ggml_moe_og_rec_ext                  * out_ext) {
    const volatile struct ggml_moe_og_rec * rec = &ring->rec[next % GGML_MOE_OG_RING];
    for (int tries = 0; tries < 4; ++tries) {
        const uint64_t s = ggml_moe_og_load_acq(&rec->seq);
        if (s < next) {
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
        out->n_slots = rec->n_slots;
        if (out_ext != NULL) {
            if (ext != NULL) {
                const volatile struct ggml_moe_og_rec_ext * er = &ext->rec[s % GGML_MOE_OG_RING];
                out_ext->flags         = er->flags;
                out_ext->n_guaranteed  = er->n_guaranteed;
                out_ext->n_skip_prefix = er->n_skip_prefix;
            } else {
                out_ext->flags         = 0;
                out_ext->n_guaranteed  = 0;
                out_ext->n_skip_prefix = 0;
            }
        }
        const int n = out->n_ids < 0 ? 0 : out->n_ids > GGML_MOE_OG_RECORD_IDS ? GGML_MOE_OG_RECORD_IDS : out->n_ids;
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
