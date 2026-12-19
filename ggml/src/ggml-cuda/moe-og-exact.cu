// Exact router-first overlapped MoE miss copy for ONEGRAPH (LLAMA_NANO_EXACT_PF=1, default off).
//
// ===================================================================================================
// BYTE / TIME MATH (NemoChonk Nano 95B-A7B, RTX 3090 / 3090 Ti sm_86, N=1 decode, 25% VRAM cache)
// ===================================================================================================
// Model geometry (src/models/nemochonk.cpp):
//   - 40 trunk blocks: 20 ME (linear GDN + MoE), 8 *E (sparse DSA + MoE), 4 M- (dense), 8 M (attn only)
//   - 28 MoE layers x 512 experts, top-10 active, ungated up/down MXFP4 (4.25 bpw = 17 B / 32 elems)
//   - Latent dim d = 768, expert hidden dim f = 4096
//   - Bytes per expert tensor: up = 768 * 4096 / 32 * 17 = 1,671,168 B (1.59375 MiB)
//                              down = 4096 * 768 / 32 * 17 = 1,671,168 B (1.59375 MiB)
//   - Total bytes per missing expert: 3,342,336 B (3.1875 MiB, 3.342 MB)
//   - Total host experts (28 layers x 512): 47,915,728,896 B = 45,696.0 MiB (44.625 GiB)
//
// Miss traffic (25% VRAM cache, ~11.4 GiB, ~3,580 pooled slots):
//   - @32K  (87.00% hit): 1.30 misses/layer -> 36.4 misses/tok -> 121.7 MB/tok -> 5.80 ms/tok @ 21 GB/s
//   - @100K (82.25% hit): 1.78 misses/layer -> 49.7 misses/tok -> 166.1 MB/tok -> 7.91 ms/tok @ 21 GB/s
//   - Single missing expert copy time over PCIe4 x16 (~21 GB/s effective):
//       3,342,336 B / 21e9 B/s = 0.159 ms (159 us)
//   - Host ClassLRU doorbell latency (off-critical-path on exact copy stream): ~15-25 us
//
// Overlap window per MoE layer (between exact router top-10 and routed MUL_MAT_ID):
//   - Moving shared expert (ffn_up_shexp + ffn_down_shexp = 2 x 3072 x 4096 x 2 B = 50.33 MB BF16,
//     ~60 us @ 850 GB/s) and ffn_latent_down (4.72 MB BF16, ~6 us) BEFORE the copy-stream wait:
//     * GDN mixer layers (20/28): ~0.25 ms mixer + 0.03 ms hc + 0.06 ms shared + 0.01 ms latent = ~0.35 ms
//       -> hides ~0.33 ms after doorbell -> ~2.0 missing experts/layer completely hidden
//     * DSA mixer layers  (8/28): ~0.40-0.65 ms mixer + 0.03 ms hc + 0.06 ms shared + 0.01 ms latent = ~0.50-0.75 ms
//       -> hides ~0.48-0.73 ms after doorbell -> ~3.0-4.6 missing experts/layer completely hidden
//   - Expected savings from trace16k miss histogram (25% cache, 1.86 misses/layer):
//     * Serial doorbell+copy: ~8.65 ms/tok -> Exposed miss tail: ~2.55-3.50 ms/tok
//     * Net saved: ~5.15-6.10 ms/tok (60-71% of miss latency hidden; 0 wasted/duplicate PCIe bytes)
//
// PCIe4 bandwidth-delay product & SM footprint (k_moe_og_exact_copy):
//   - PCIe4 x16 RTT ~1.5 us x 24 GB/s = 36 KB in flight needed to saturate link.
//   - Default launch: 16 CTAs x 128 threads = 2,048 threads, 4 x int4 (16-byte __ldcs streaming loads)
//     in flight per thread = 64 B/thread x 2,048 = 128 KB in flight (~3.5x BDP -> full ~21-24 GB/s).
//   - Registers (CUDA 12.4 sm_86, __launch_bounds__(128, 4)): exact_copy = 58 regs/thread (0 spill,
//     ~8 CTAs/SM, ~12.5% SM reg file per CTA); exact_verify_apply = 60 regs/thread (0 spill).
//   - Shared memory: exact_copy = 4,612 B/CTA; exact_verify_apply = 6,928 B/CTA (<7% of Ampere 100 KB SMEM).
//   - HBM write load: 21 GB/s / 936 GB/s = 2.2% of RTX 3090 HBM bandwidth; __ldcs avoids L2 read thrash.
//   - High-priority copy stream + cudaGraphInstantiateFlagUseNodePriority ensures copy CTAs launch
//     immediately at the start of attention instead of queueing behind mixer waves on CUDA graph replay.
//
//   - Projection-level pipelining (Section 7.3, default ON under LLAMA_NANO_EXACT_PF=1, kill switch
//     LLAMA_NANO_EXACT_PF_PROJ=0): when EXACT_BEGIN receives down_bank as src[3], the copy phase splits
//     into phase 0 (up/gate slices -> ev_up_done) and phase 1 (down slices -> ev_done). WAIT_UP joins
//     ev_up_done so MUL_MAT_ID(up_exps) + relu_clamp + sqr (~55-70 us) run concurrently while down slices
//     finish copying, then WAIT_DOWN joins ev_done immediately before MUL_MAT_ID(down_exps). Every
//     descriptor is partitioned strictly by dst in [down_lo, down_hi): zero duplicates, zero skipped bytes.
//
// Correctness & zero-race ordering (unified demand+prefetch inside ONEGRAPH CUDA graph):
//   main stream:  MUL_MAT_ID(L-1) -> router_topk(L) -> record(ev_fork) -> attn_norm + mixer(L) + shared(L) + latent(L)
//                 -> wait(ev_up_done) -> up_exps + relu_sqr -> wait(ev_done) -> down_exps(L)
//   copy stream:                                        wait(ev_fork) -> exact_plan(L) -> copy_up -> record(ev_up_done)
//                                                                                      -> copy_down -> record(ev_done)
//   1. ev_fork is strictly after MUL_MAT_ID(L-1), so victim slots evicted by exact_plan(L)/exact_copy(L)
//      are never still read by layer L-1.
//   2. At most one layer is active on copy stream at any instant; map, ctrl, and ring have zero races.
//   3. ev_done is strictly after exact_plan(L) and exact_copy(L), so MUL_MAT_ID(L) sees all weights & slots.
//   4. EXACT_WAIT pins both begin_slots (src[0]) and router top-k ids (src[3]) live in ggml_gallocr across
//      attn_norm + mixer + shared_expert so graph scratch cannot overwrite ids while exact_plan reads them.
//   5. Host worker executes the exact same ClassLRU policy with zero CUDA calls (no driver-lock deadlock).
//   6. Every miss is copied once into its permanent cache slot: copied_bytes == misses * expert_bytes.

#include "moe-og-exact.cuh"
#include "ggml-backend-impl.h"
#include "ggml-moe-onegraph.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>

static __device__ __forceinline__ unsigned long long exact_ld_volatile_u64(const unsigned long long * p) {
    unsigned long long v;
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    v = *(const volatile unsigned long long *) p;
#else
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
#endif
    return v;
}

static __device__ __forceinline__ unsigned long long exact_ld_acquire_sys_u64(const unsigned long long * p) {
    unsigned long long v;
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    v = *(const volatile unsigned long long *) p;
    __threadfence_system();
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
#else
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    __threadfence_system();
#endif
    return v;
}

static __device__ __forceinline__ int exact_ld_relaxed_sys_i32(const int * p) {
    int v;
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    v = *(const volatile int *) p;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.relaxed.sys.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#else
    asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#endif
    return v;
}

static __device__ __forceinline__ int exact_ld_volatile_i32(const int * p) {
    int v;
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    v = *(const volatile int *) p;
#else
    asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
#endif
    return v;
}

static __device__ __forceinline__ unsigned long long exact_now_ns() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return 0ULL;
#else
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
}

static __device__ __forceinline__ int4 exact_ldcs_i4(const int4 * p) {
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return __ldcs(p);
#else
    return *p;
#endif
}

// Kernel 1 (on high-priority copy stream):
//   - Checks exact router top-k IDs against device slot map
//   - Publishes record to pinned ONEGRAPH ring (same protocol & host ClassLRU worker)
//   - On all-hit: writes begin_slots and returns immediately (~3 us)
//   - On miss: waits on copy stream (NOT compute stream!) for host LRU plan, applies map updates,
//     writes final begin_slots, and hands copy descriptors to k_moe_og_exact_copy.
__launch_bounds__(GGML_MOE_OG_MAX_IDS, 4)
static __global__ void k_moe_og_exact_plan(
        const int32_t * __restrict__ ids,
        int n_ids,
        int n_used,
        int32_t * map_base,
        int row,
        int n_expert,
        int n_slots,
        unsigned long long * ctrl,
        ggml_moe_og_ring * ring,
        int layer,
        int32_t * __restrict__ begin_slots,
        unsigned long long timeout_ns) {
    __shared__ int s_ids[GGML_MOE_OG_MAX_IDS];
    __shared__ int s_upd[GGML_MOE_OG_MAX_UPD * 2];
    __shared__ unsigned long long s_seq;
    __shared__ unsigned long long s_state;
    __shared__ int s_n_upd;
    __shared__ int s_n_copy_rx;

    const int t = threadIdx.x;
    const int32_t * map_row = map_base + (size_t) row * n_expert;

    const int e = t < n_ids ? ids[t] : -1;
    const bool valid = e >= 0 && e < n_expert;
    const int slot0 = valid ? exact_ld_volatile_i32((const int *) (map_row + e)) : -1;
    // Negative map entries (e.g. sentinel/masked routes) stay -1 and never miss.
    const bool active = valid && slot0 >= 0;
    s_ids[t] = active ? e : -1;
    __syncthreads();

    // Count distinct active hits and misses to match moe_cache_lru::plan() even if ids contains duplicates.
    bool first_occ = active;
    if (first_occ) {
        for (int j = 0; j < t; ++j) {
            if (s_ids[j] == e) {
                first_occ = false;
                break;
            }
        }
    }
    const int n_hits_u   = __syncthreads_count(first_occ && slot0 < n_slots);
    const int n_misses_u = __syncthreads_count(first_occ && slot0 >= n_slots);
    const int miss       = n_misses_u > 0 ? 1 : 0;

    if (t == 0) {
        const unsigned long long t_begin = exact_now_ns();
        const unsigned long long seq = ctrl[0] + 1ULL;
        ctrl[0] = seq;
        ctrl[1] = seq;
        ctrl[5] = t_begin;
        s_seq       = seq;
        s_n_upd     = 0;
        s_n_copy_rx = 0;
        s_state     = 0ULL;

        ggml_moe_og_rec * rec = &ring->rec[seq % GGML_MOE_OG_RING];
        *(volatile unsigned long long *) &rec->seq = 0ULL;
        __threadfence_system();
        rec->layer   = layer;
        rec->n_ids   = n_ids;
        rec->n_used  = n_used;
        rec->need         = miss;
        rec->row          = row;
        rec->n_slots      = n_slots;
        rec->flags        = 0;
        rec->n_guaranteed = 0;
    }
    __syncthreads();

    const unsigned long long seq = s_seq;
    if (t < n_ids) {
        ring->rec[seq % GGML_MOE_OG_RING].ids[t] = active ? e : -1;
    }
    __threadfence_system();
    __syncthreads();

    if (t == 0) {
        ggml_moe_og_rec * rec = &ring->rec[seq % GGML_MOE_OG_RING];
        *(volatile unsigned long long *) &rec->seq   = seq;
        *(volatile unsigned long long *) &ring->last = seq;
        __threadfence_system();

        ggml_moe_og_exact_stats * st = (ggml_moe_og_exact_stats *) (uintptr_t) ring->exact_stats_ptr;
        unsigned long long state = 0ULL;
        if (!miss) {
            const unsigned long long t_now = exact_now_ns();
            ctrl[2]  = 0ULL;
            ctrl[4]  = t_now;
            ctrl[6]  = t_now;
            ctrl[7]  = 0ULL;
            ctrl[8]  = 0ULL;
            ctrl[11] = 0ULL;
            ctrl[12] = 0ULL;
            if (st != nullptr) {
                st->layers_begun   += 1ULL;
                st->layers_all_hit += 1ULL;
                st->cache_hits     += (uint64_t) n_hits_u;
                __threadfence_system();
            }
        } else {
            state = 1ULL;
            const unsigned long long t_spin0 = exact_now_ns();
            while (exact_ld_acquire_sys_u64((const unsigned long long *) &rec->done) != seq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                __nanosleep(256);
#endif
                if (timeout_ns > 0ULL && exact_now_ns() - t_spin0 > timeout_ns) {
                    if (*(volatile unsigned long long *) &ring->error == 0ULL) {
                        *(volatile unsigned long long *) &ring->error = seq;
                    }
                    __threadfence_system();
                    state = 2ULL;
                    break;
                }
            }
            if (state == 1ULL) {
                // B1: system-scope acquire fence after host release store to rec->done, before reading response fields.
                __threadfence_system();
            }
            const unsigned long long t_spin1 = exact_now_ns();
            s_state     = state;
            s_n_upd     = state == 1ULL ? max(0, min(exact_ld_relaxed_sys_i32(&rec->n_upd),  GGML_MOE_OG_MAX_UPD))  : 0;
            s_n_copy_rx = state == 1ULL ? max(0, min(exact_ld_relaxed_sys_i32(&rec->n_copy), GGML_MOE_OG_MAX_COPY)) : 0;
            ctrl[2]     = state;
            // ctrl[7] low 32 = distinct misses this layer; high 32 = 0 (cta_done counter for exact_copy)
            ctrl[7]     = (unsigned long long) (uint32_t) n_misses_u;
            ctrl[8]     = 0ULL;
            ctrl[11]    = 0ULL;
            ctrl[12]    = 0ULL;
            if (st != nullptr) {
                st->layers_begun     += 1ULL;
                st->layers_with_miss += 1ULL;
                st->cache_hits       += (uint64_t) n_hits_u;
                st->misses           += (uint64_t) n_misses_u;
                if (t_spin1 >= t_spin0) {
                    st->plan_wait_ns += (uint64_t) (t_spin1 - t_spin0);
                }
                if (state == 2ULL) {
                    st->errors += 1ULL;
                }
                __threadfence_system();
            }
        }
    }
    __syncthreads();

    if (!miss) {
        if (t < n_ids) {
            begin_slots[t] = active ? slot0 : -1;
        }
        return;
    }

    const int n_upd = s_n_upd;
    if (n_upd > 0) {
        const ggml_moe_og_rec * rec = &ring->rec[seq % GGML_MOE_OG_RING];
        const int * u32 = (const int *) rec->upd;
        for (int i = t; i < n_upd * 2; i += blockDim.x) {
            s_upd[i] = exact_ld_relaxed_sys_i32(u32 + i);
        }
        __syncthreads();
        for (int u = t; u < n_upd; u += blockDim.x) {
            map_base[s_upd[2 * u]] = s_upd[2 * u + 1]; // distinct keys guaranteed by host worker
        }
        __syncthreads();
    }

    // B2: validate EVERY active route against its resolved device map slot BEFORE clamping to 0.
    // An incomplete update list or zero-copy response on a real miss must set a sticky protocol error,
    // abort copy execution, and preserve the exact unresolved count in ctrl[8] across both projection joins.
    int raw_slot = -1;
    if (t < n_ids && active) {
        raw_slot = map_base[(size_t) row * n_expert + e];
    }
    const bool unresolved = (t < n_ids) && active && (raw_slot < 0 || raw_slot >= n_slots);
    const int n_bad_u = __syncthreads_count(first_occ && unresolved);

    if (t == 0) {
        const bool copy_missing = (s_state == 1ULL && s_n_copy_rx <= 0);
        if (s_state == 2ULL || n_bad_u > 0 || copy_missing) {
            if (*(volatile unsigned long long *) &ring->error == 0ULL) {
                *(volatile unsigned long long *) &ring->error = seq;
            }
            __threadfence_system();
            ggml_moe_og_exact_stats * st = (ggml_moe_og_exact_stats *) (uintptr_t) ring->exact_stats_ptr;
            if (s_state == 1ULL && st != nullptr) {
                st->errors += 1ULL;
                __threadfence_system();
            }
            ctrl[2] = 2ULL; // abort k_moe_og_exact_copy and mark error for finish_up / finish
            ctrl[8] = (unsigned long long) (uint32_t) (n_bad_u > 0 ? n_bad_u : n_misses_u);
        } else {
            ctrl[8] = 0ULL;
            // Record copy-phase start timestamp right before k_moe_og_exact_copy launches on this stream.
            ctrl[6] = exact_now_ns();
        }
    }

    if (t < n_ids) {
        int slot = -1;
        if (active) {
            slot = (raw_slot >= 0 && raw_slot < n_slots) ? raw_slot : 0; // clamp ONLY after B2 validation & error publication
        }
        begin_slots[t] = slot;
    }
}

// Kernel 2 (on high-priority copy stream):
//   - Vectorized 16-byte (__ldcs, 4-in-flight) PCIe copy of ONLY the missing experts planned by kernel 1.
//   - phase == -1: copy all descriptors (whole-expert mode).
//   - phase ==  0: copy ONLY non-down (up/gate) descriptors (dst not in [down_lo, down_hi)); last CTA
//                  resets cta_done to 0 for phase 1 and timestamps ctrl[4] = t_up_done.
//   - phase ==  1: copy ONLY down descriptors (dst in [down_lo, down_hi)); last CTA timestamps
//                  ctrl[6] = t_down_done and commits copied_experts + total copy_ns.
//   - Low CTA count (default 16 x 128 = 2,048 threads) saturates PCIe4 x16 while keeping >80% of SMs
//     and >97% of HBM bandwidth free for concurrent attention + shared expert + up_exps on the main stream.
__launch_bounds__(128, 4)
static __global__ void k_moe_og_exact_copy(
        unsigned long long * ctrl,
        ggml_moe_og_ring * ring,
        unsigned long long down_lo,
        unsigned long long down_hi,
        int phase) {
    __shared__ unsigned long long s_copy[GGML_MOE_OG_MAX_COPY * 3];
    __shared__ int s_n_copy;

    const unsigned long long state = ctrl[2];
    if (state != 1ULL) {
        return; // all hits (0) or timeout (2): exit immediately, zero PCIe traffic
    }

    const unsigned long long seq = ctrl[1];
    const ggml_moe_og_rec * rec = &ring->rec[seq % GGML_MOE_OG_RING];
    const int t = threadIdx.x;

    if (t == 0) {
        s_n_copy = max(0, min(rec->n_copy, GGML_MOE_OG_MAX_COPY));
    }
    __syncthreads();

    const int n_copy = s_n_copy;
    const unsigned long long * c64 = (const unsigned long long *) rec->copy;
    for (int i = t; i < n_copy * 3; i += blockDim.x) {
        s_copy[i] = c64[i];
    }
    __syncthreads();

    const size_t step = (size_t) gridDim.x * blockDim.x;
    const size_t i0   = (size_t) blockIdx.x * blockDim.x + t;
    unsigned long long phase_bytes = 0ULL;
    unsigned long long phase_descs = 0ULL;

    for (int c = 0; c < n_copy; ++c) {
        const unsigned long long dst_u = s_copy[3 * c + 1];
        if (phase >= 0) {
            const bool is_down = (dst_u >= down_lo && dst_u < down_hi);
            if ((phase == 0 && is_down) || (phase == 1 && !is_down)) {
                continue;
            }
        }
        const char * src   = (const char *) (uintptr_t) s_copy[3 * c + 0];
        char       * dst   = (char *)       (uintptr_t) dst_u;
        const size_t bytes = (size_t)                   s_copy[3 * c + 2];
        if (bytes == 0u) {
            continue;
        }
        phase_bytes += (unsigned long long) bytes;
        phase_descs += 1ULL;

        if ((((uintptr_t) src | (uintptr_t) dst | bytes) & 15u) == 0u) {
            const int4 * __restrict__ s4 = (const int4 *) src;
            int4       * __restrict__ d4 = (int4 *)       dst;
            const size_t n16 = bytes >> 4;
            size_t i = i0;
            for (; n16 > 3 * step && i < n16 - 3 * step; i += 4 * step) {
                const int4 v0 = exact_ldcs_i4(s4 + i);
                const int4 v1 = exact_ldcs_i4(s4 + i + step);
                const int4 v2 = exact_ldcs_i4(s4 + i + 2 * step);
                const int4 v3 = exact_ldcs_i4(s4 + i + 3 * step);
                d4[i]            = v0;
                d4[i + step]     = v1;
                d4[i + 2 * step] = v2;
                d4[i + 3 * step] = v3;
            }
            for (; n16 > step && i < n16 - step; i += 2 * step) {
                const int4 v0 = exact_ldcs_i4(s4 + i);
                const int4 v1 = exact_ldcs_i4(s4 + i + step);
                d4[i]        = v0;
                d4[i + step] = v1;
            }
            for (; i < n16; i += step) {
                d4[i] = exact_ldcs_i4(s4 + i);
            }
        } else {
            for (size_t i = i0; i < bytes; i += step) {
                dst[i] = src[i];
            }
        }
    }

    __syncthreads();
    if (t == 0) {
        // Ensure all VRAM writes from this CTA are visible before signaling completion.
        __threadfence();
        unsigned int * cta_done_ptr = ((unsigned int *) (ctrl + 7)) + 1;
        const unsigned int prev = atomicAdd(cta_done_ptr, 1u);
        if (prev + 1u == (unsigned int) gridDim.x) {
            const unsigned long long t_done = exact_now_ns();
            ggml_moe_og_exact_stats * st = (ggml_moe_og_exact_stats *) (uintptr_t) ring->exact_stats_ptr;
            if (phase == 0) {
                // Phase 0 (up/gate) finished: reset cta_done for phase 1 (down) and record t_up_done + physical coverage.
                *(volatile unsigned int *) cta_done_ptr = 0u;
                ctrl[4]  = t_done;
                ctrl[11] = phase_descs;
                ctrl[12] = phase_bytes;
                __threadfence();
                if (st != nullptr && phase_bytes > 0ULL) {
                    st->copied_descs += (uint64_t) phase_descs;
                    st->copied_bytes += (uint64_t) phase_bytes;
                    __threadfence_system();
                }
            } else {
                // Phase -1 (whole expert) or Phase 1 (down): commit final completion timestamp & physical transfer stats.
                const unsigned long long t_start = ctrl[6];
                ctrl[6] = t_done;
                const unsigned long long layer_descs = (phase == 1 ? ctrl[11] : 0ULL) + phase_descs;
                const unsigned long long layer_bytes = (phase == 1 ? ctrl[12] : 0ULL) + phase_bytes;
                ctrl[11] = layer_descs;
                ctrl[12] = layer_bytes;
                __threadfence();
                if (st != nullptr) {
                    const uint32_t n_miss_l = (uint32_t) (exact_ld_volatile_u64(ctrl + 7) & 0xffffffffULL);
                    if (phase_bytes > 0ULL) {
                        st->copied_descs += (uint64_t) phase_descs;
                        st->copied_bytes += (uint64_t) phase_bytes;
                    }
                    if (layer_descs > 0ULL && layer_bytes > 0ULL) {
                        st->copied_experts += (uint64_t) n_miss_l;
                    }
                    if (t_done >= t_start) {
                        st->copy_ns += (uint64_t) (t_done - t_start);
                    }
                    __threadfence_system();
                }
            }
        }
    }
}

// S6: tiny 1-thread arrival marker launched on ctx.stream() IMMEDIATELY BEFORE cudaStreamWaitEvent so
// ready_before_wait vs waited_layers and wait_stall_ns measure true pre-wait arrival rather than post-wait slack.
__launch_bounds__(1, 1)
static __global__ void k_moe_og_exact_mark_arrive(unsigned long long * dst_ts) {
    *dst_ts = exact_now_ns();
}

// Kernel 3a (on main compute stream, immediately after cudaStreamWaitEvent(ev_up_done) in pipelined mode):
//   - Copies resolved slot indices begin_slots -> up_slots so up_exps can start while down_exps still copies.
//   - Preserves B2 failure state in ctrl[2]/ctrl[8] intact for WAIT_DOWN; never counts error layers as ready.
//   - Measures true pre-wait arrival (ctrl[9] vs ctrl[4]) and up_wait_stall_ns (S6).
__launch_bounds__(GGML_MOE_OG_MAX_IDS, 4)
static __global__ void k_moe_og_exact_finish_up(
        const int32_t * __restrict__ begin_slots,
        int n_ids,
        int n_slots,
        const unsigned long long * __restrict__ ctrl,
        ggml_moe_og_ring * ring,
        int32_t * __restrict__ up_slots) {
    const int t = threadIdx.x;
    if (t < n_ids) {
        int s = begin_slots[t];
        if (s >= n_slots) {
            s = 0;
        }
        up_slots[t] = s;
    }
    if (t == 0) {
        ggml_moe_og_exact_stats * st = (ggml_moe_og_exact_stats *) (uintptr_t) ring->exact_stats_ptr;
        if (st != nullptr && ctrl[2] == 1ULL && ctrl[8] == 0ULL) {
            const unsigned long long t_join_up   = exact_now_ns();
            const unsigned long long t_up_done   = ctrl[4];
            const unsigned long long t_arrive_up = ctrl[9];
            if (t_arrive_up >= t_up_done) {
                st->up_ready_before_wait += 1ULL;
            } else {
                st->up_waited_layers += 1ULL;
                if (t_join_up > t_arrive_up) {
                    st->up_wait_stall_ns += (uint64_t) (t_join_up - t_arrive_up);
                }
            }
            __threadfence_system();
        }
    }
}

// Kernel 3 (on main compute stream, immediately after cudaStreamWaitEvent(ev_done)):
//   - Copies final resolved slots from begin_slots -> wait_slots (40 B for top-10)
//   - Preserves B2 pre-clamp unresolved count (ctrl[8]) and requires physical copy coverage (ctrl[11]/ctrl[12])
//     before crediting exact_hits; publishes sticky ring->error on any inconsistency.
//   - Records true pre-wait arrival readiness (ctrl[10] vs ctrl[6]), overlap_window_ns, and wait_stall_ns (S6).
__launch_bounds__(GGML_MOE_OG_MAX_IDS, 4)
static __global__ void k_moe_og_exact_finish(
        const int32_t * __restrict__ begin_slots,
        int n_ids,
        int n_slots,
        const unsigned long long * __restrict__ ctrl,
        ggml_moe_og_ring * ring,
        int32_t * __restrict__ wait_slots) {
    const int t = threadIdx.x;
    int bad = 0;
    if (t < n_ids) {
        int s = begin_slots[t];
        if (s >= n_slots) {
            bad = 1;
            s = 0;
        }
        wait_slots[t] = s;
    }
    const int n_bad_fin = __syncthreads_count(bad);
    if (t == 0) {
        const unsigned long long t_join      = exact_now_ns();
        const unsigned long long seq         = ctrl[1];
        const unsigned long long state       = ctrl[2];
        const unsigned long long t_begin     = ctrl[5];
        const unsigned long long t_cpdone    = ctrl[6];
        const uint32_t           n_miss_l    = (uint32_t) (ctrl[7] & 0xffffffffULL);
        const uint32_t           n_bad_plan  = (uint32_t) (ctrl[8] & 0xffffffffULL);
        const unsigned long long t_arrive_dn = ctrl[10];
        const unsigned long long layer_descs = ctrl[11];
        const unsigned long long layer_bytes = ctrl[12];
        const bool copy_absent = (state == 1ULL && (layer_descs == 0ULL || layer_bytes == 0ULL));
        const bool failed = (state == 2ULL || n_bad_plan > 0u || n_bad_fin > 0 || copy_absent);
        if (failed && *(volatile unsigned long long *) &ring->error == 0ULL) {
            *(volatile unsigned long long *) &ring->error = seq;
            __threadfence_system();
        }
        ggml_moe_og_exact_stats * st = (ggml_moe_og_exact_stats *) (uintptr_t) ring->exact_stats_ptr;
        if (st != nullptr) {
            if (t_arrive_dn >= t_begin) {
                st->overlap_window_ns += (uint64_t) (t_arrive_dn - t_begin);
            }
            if (failed) {
                const uint32_t n_unres = n_bad_plan > 0u ? n_bad_plan : (n_bad_fin > 0 ? (uint32_t) n_bad_fin : n_miss_l);
                st->still_missing += (uint64_t) n_unres;
                if (state != 2ULL) {
                    st->errors += 1ULL;
                }
            } else if (state == 1ULL) {
                st->exact_hits += (uint64_t) n_miss_l;
                if (t_arrive_dn >= t_cpdone) {
                    st->ready_before_wait += 1ULL;
                } else {
                    st->waited_layers += 1ULL;
                    if (t_join > t_arrive_dn) {
                        st->wait_stall_ns += (uint64_t) (t_join - t_arrive_dn);
                    }
                }
            }
            __threadfence_system();
        }
    }
}

namespace {

// B4 + S4: per-CUDA-backend-context ownership of the exact copy stream, events, pending join token,
// and active-graph flag (zero device-global or process-wide mutable state).
struct moe_og_exact_ctx_state {
    int                 device          = -1;
    cudaStream_t        stream          = nullptr;
    cudaEvent_t         ev_fork         = nullptr;
    cudaEvent_t         ev_up_done      = nullptr;
    cudaEvent_t         ev_done         = nullptr;
    bool                pending         = false;
    bool                up_pending      = false;
    bool                graph_has_exact = false;
    int                 pending_row     = -1;
    int                 pending_layer   = -1;
    const ggml_tensor * pending_begin   = nullptr;
};

static std::mutex g_exact_mu;
static std::unordered_map<const ggml_backend_cuda_context *, std::unique_ptr<moe_og_exact_ctx_state>> g_exact_ctxs;

static int exact_copy_blocks() {
    static const int blocks = [] {
        const char * e = std::getenv("LLAMA_NANO_EXACT_PF_BLOCKS");
        if (!e || !e[0]) {
            return 16;
        }
        const int v = std::atoi(e);
        return v < 1 ? 1 : (v > 64 ? 64 : v);
    }();
    return blocks;
}

static moe_og_exact_ctx_state * exact_find_state(const ggml_backend_cuda_context * ctx) {
    if (ctx == nullptr) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_exact_mu);
    const auto it = g_exact_ctxs.find(ctx);
    return it != g_exact_ctxs.end() ? it->second.get() : nullptr;
}

// Create per-context high-priority copy stream and events for `ctx` (must run outside CUDA stream capture).
static moe_og_exact_ctx_state * exact_ensure_state(const ggml_backend_cuda_context & ctx) {
    GGML_ASSERT(ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES);
    {
        std::lock_guard<std::mutex> lock(g_exact_mu);
        const auto it = g_exact_ctxs.find(&ctx);
        if (it != g_exact_ctxs.end() && it->second->stream != nullptr &&
                it->second->ev_fork != nullptr && it->second->ev_up_done != nullptr && it->second->ev_done != nullptr) {
            return it->second.get();
        }
    }
    int prev_dev = ctx.device;
    const bool restore_dev = cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != ctx.device;
    if (!restore_dev) {
        (void) cudaGetLastError();
    }
    ggml_cuda_set_device(ctx.device);

    auto fresh = std::make_unique<moe_og_exact_ctx_state>();
    fresh->device = ctx.device;
    int lo = 0, hi = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    CUDA_CHECK(cudaStreamCreateWithPriority(&fresh->stream, cudaStreamNonBlocking, hi));
    CUDA_CHECK(cudaEventCreateWithFlags(&fresh->ev_fork, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&fresh->ev_up_done, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&fresh->ev_done, cudaEventDisableTiming));

    if (restore_dev) {
        ggml_cuda_set_device(prev_dev);
    }

    std::unique_ptr<moe_og_exact_ctx_state> discard;
    moe_og_exact_ctx_state * result = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_exact_mu);
        auto & slot = g_exact_ctxs[&ctx];
        if (!slot) {
            slot = std::move(fresh);
        } else {
            discard = std::move(fresh);
        }
        result = slot.get();
    }
    if (discard) {
        int pd = discard->device;
        const bool rd = cudaGetDevice(&pd) == cudaSuccess && pd != discard->device;
        if (!rd) { (void) cudaGetLastError(); }
        ggml_cuda_set_device(discard->device);
        (void) cudaEventDestroy(discard->ev_done);
        (void) cudaEventDestroy(discard->ev_up_done);
        (void) cudaEventDestroy(discard->ev_fork);
        (void) cudaStreamDestroy(discard->stream);
        if (rd) { ggml_cuda_set_device(pd); }
    }
    return result;
}

static bool exact_cgraph_has_begin(const ggml_cgraph * cgraph) {
    if (cgraph == nullptr) {
        return false;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node != nullptr && node->op == GGML_OP_MOE_OG_SLOTS &&
                ((const int32_t *) node->op_params)[5] == GGML_MOE_OG_MODE_EXACT_BEGIN) {
            return true;
        }
    }
    return false;
}

} // namespace

void ggml_cuda_moe_og_exact_prepare_capture(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    const bool has_exact = exact_cgraph_has_begin(cgraph);
    if (has_exact) {
        moe_og_exact_ctx_state * st = exact_ensure_state(ctx);
        st->graph_has_exact = true;
    } else if (moe_og_exact_ctx_state * st = exact_find_state(&ctx)) {
        st->graph_has_exact = false;
    }
}

bool ggml_cuda_moe_og_exact_ctx_has_graph(const ggml_backend_cuda_context * ctx) {
    const moe_og_exact_ctx_state * st = exact_find_state(ctx);
    return st != nullptr && st->graph_has_exact;
}

bool ggml_cuda_moe_og_exact_pending(const ggml_backend_cuda_context & ctx) {
    const moe_og_exact_ctx_state * st = exact_find_state(&ctx);
    return st != nullptr && st->pending;
}

void ggml_cuda_moe_og_exact_graph_end(ggml_backend_cuda_context & ctx) {
    moe_og_exact_ctx_state * st = exact_find_state(&ctx);
    if (st != nullptr && st->pending && st->ev_done != nullptr) {
        CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), st->ev_done, 0));
        st->pending       = false;
        st->up_pending    = false;
        st->pending_row   = -1;
        st->pending_layer = -1;
        st->pending_begin = nullptr;
    }
}

void ggml_cuda_moe_og_exact_free(const ggml_backend_cuda_context * ctx) {
    if (ctx == nullptr) {
        return;
    }
    std::unique_ptr<moe_og_exact_ctx_state> owned;
    {
        std::lock_guard<std::mutex> lock(g_exact_mu);
        const auto it = g_exact_ctxs.find(ctx);
        if (it == g_exact_ctxs.end()) {
            return;
        }
        owned = std::move(it->second);
        g_exact_ctxs.erase(it);
    }
    if (!owned) {
        return;
    }
    int prev_dev = owned->device;
    const bool restore_dev = cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != owned->device;
    if (!restore_dev) {
        (void) cudaGetLastError();
    }
    if (owned->device >= 0) {
        ggml_cuda_set_device(owned->device);
    }
    if (owned->stream != nullptr) {
        (void) cudaStreamSynchronize(owned->stream);
    }
    if (owned->ev_done != nullptr)    { (void) cudaEventDestroy(owned->ev_done); }
    if (owned->ev_up_done != nullptr) { (void) cudaEventDestroy(owned->ev_up_done); }
    if (owned->ev_fork != nullptr)    { (void) cudaEventDestroy(owned->ev_fork); }
    if (owned->stream != nullptr)     { (void) cudaStreamDestroy(owned->stream); }
    if (restore_dev) {
        ggml_cuda_set_device(prev_dev);
    }
}

void ggml_backend_cuda_moe_og_exact_sync(ggml_backend_t backend) {
    if (!backend || !ggml_backend_is_cuda(backend)) {
        return;
    }
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    cudaStream_t copy_stream = nullptr;
    int dev = -1;
    {
        std::lock_guard<std::mutex> lock(g_exact_mu);
        const auto it = g_exact_ctxs.find(ctx);
        if (it != g_exact_ctxs.end() && it->second != nullptr) {
            copy_stream = it->second->stream;
            dev         = it->second->device;
        }
    }
    if (copy_stream != nullptr && dev >= 0) {
        int prev_dev = dev;
        const bool restore_dev = cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != dev;
        if (!restore_dev) {
            (void) cudaGetLastError();
        }
        ggml_cuda_set_device(dev);
        (void) cudaStreamSynchronize(copy_stream);
        if (restore_dev) {
            ggml_cuda_set_device(prev_dev);
        }
    }
}

void ggml_cuda_moe_og_exact_begin(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ids  = dst->src[0];
    ggml_tensor       * map  = dst->src[1];
    ggml_tensor       * ctrl = dst->src[2];

    const int32_t * p = (const int32_t *) dst->op_params;
    const int row        = p[0];
    const int layer      = p[1];
    const int n_slots    = p[2];
    const int n_used     = p[3];
    const int timeout_ms = p[4];
    int64_t ring_i = 0;
    memcpy(&ring_i, p + 6, sizeof(ring_i));
    auto * ring = (ggml_moe_og_ring *) (intptr_t) ring_i;

    const int n_ids    = (int) ggml_nelements(ids);
    const int n_expert = (int) map->ne[0];
    const unsigned long long timeout_ns = (unsigned long long) (timeout_ms > 0 ? timeout_ms : 10000) * 1000000ULL;

    moe_og_exact_ctx_state * st = nullptr;
    {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap));
        if (cap != cudaStreamCaptureStatusNone) {
            // ggml_cuda_moe_og_exact_prepare_capture() pre-created this context's stream/events before capture.
            st = exact_find_state(&ctx);
            GGML_ASSERT(st != nullptr && st->stream != nullptr && st->ev_fork != nullptr &&
                        st->ev_up_done != nullptr && st->ev_done != nullptr);
        } else {
            st = exact_ensure_state(ctx);
        }
    }

    // Defense-in-depth: if an earlier BEGIN on THIS context was never joined, join it now so stream order stays strict.
    if (st->pending) {
        CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), st->ev_done, 0));
        st->pending       = false;
        st->up_pending    = false;
        st->pending_row   = -1;
        st->pending_layer = -1;
        st->pending_begin = nullptr;
    }

    // Fork this context's dedicated high-priority copy stream immediately after router top-k on main stream.
    CUDA_CHECK(cudaEventRecord(st->ev_fork, ctx.stream()));
    CUDA_CHECK(cudaStreamWaitEvent(st->stream, st->ev_fork, 0));

    k_moe_og_exact_plan<<<1, GGML_MOE_OG_MAX_IDS, 0, st->stream>>>(
            (const int32_t *) ids->data,
            n_ids,
            n_used,
            (int32_t *) map->data,
            row,
            n_expert,
            n_slots,
            (unsigned long long *) ctrl->data,
            ring,
            layer,
            (int32_t *) dst->data,
            timeout_ns);
    CUDA_CHECK(cudaGetLastError());

    const ggml_tensor * down_bank = dst->src[3];
    const bool proj_pipe = (down_bank != nullptr);
    if (proj_pipe) {
        GGML_ASSERT(down_bank->data != nullptr && ggml_nbytes(down_bank) > 0);
    }
    const int n_blocks = exact_copy_blocks();
    if (proj_pipe) {
        const unsigned long long down_lo = (unsigned long long) (uintptr_t) down_bank->data;
        const unsigned long long down_hi = down_lo + (unsigned long long) ggml_nbytes(down_bank);
        // Phase 0: copy up/gate slices first and signal ev_up_done so up_exps starts while down_exps still copies.
        k_moe_og_exact_copy<<<n_blocks, 128, 0, st->stream>>>(
                (unsigned long long *) ctrl->data, ring, down_lo, down_hi, 0);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(st->ev_up_done, st->stream));

        // Phase 1: copy down slices and signal ev_done before down_exps consumes them.
        k_moe_og_exact_copy<<<n_blocks, 128, 0, st->stream>>>(
                (unsigned long long *) ctrl->data, ring, down_lo, down_hi, 1);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(st->ev_done, st->stream));
        st->pending       = true;
        st->up_pending    = true;
        st->pending_row   = row;
        st->pending_layer = layer;
        st->pending_begin = dst;
    } else {
        k_moe_og_exact_copy<<<n_blocks, 128, 0, st->stream>>>(
                (unsigned long long *) ctrl->data, ring, 0ULL, 0ULL, -1);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(st->ev_done, st->stream));
        st->pending       = true;
        st->up_pending    = false;
        st->pending_row   = row;
        st->pending_layer = layer;
        st->pending_begin = dst;
    }
}

void ggml_cuda_moe_og_exact_wait(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * begin_slots = dst->src[0];
    const ggml_tensor * ctrl        = dst->src[2];

    const int32_t * p = (const int32_t *) dst->op_params;
    const int row     = p[0];
    const int layer   = p[1];
    const int n_slots = p[2];
    int64_t ring_i = 0;
    memcpy(&ring_i, p + 6, sizeof(ring_i));
    auto * ring = (ggml_moe_og_ring *) (intptr_t) ring_i;

    const int n_ids = (int) ggml_nelements(begin_slots);

    // S6: record true main-stream arrival timestamp BEFORE waiting on ev_done.
    k_moe_og_exact_mark_arrive<<<1, 1, 0, ctx.stream()>>>((unsigned long long *) ctrl->data + 10);
    CUDA_CHECK(cudaGetLastError());

    // B4: require matching open BEGIN (or WAIT_UP) on THIS context -- never silently skip a lost join.
    moe_og_exact_ctx_state * st = exact_find_state(&ctx);
    GGML_ASSERT(st != nullptr && st->pending && !st->up_pending && st->ev_done != nullptr &&
                st->pending_begin == begin_slots && st->pending_row == row && st->pending_layer == layer);
    CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), st->ev_done, 0));
    st->pending       = false;
    st->up_pending    = false;
    st->pending_row   = -1;
    st->pending_layer = -1;
    st->pending_begin = nullptr;

    k_moe_og_exact_finish<<<1, GGML_MOE_OG_MAX_IDS, 0, ctx.stream()>>>(
            (const int32_t *) begin_slots->data,
            n_ids,
            n_slots,
            (const unsigned long long *) ctrl->data,
            ring,
            (int32_t *) dst->data);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_moe_og_exact_wait_up(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * begin_slots = dst->src[0];
    const ggml_tensor * ctrl        = dst->src[2];

    const int32_t * p = (const int32_t *) dst->op_params;
    const int row     = p[0];
    const int layer   = p[1];
    const int n_slots = p[2];
    int64_t ring_i = 0;
    memcpy(&ring_i, p + 6, sizeof(ring_i));
    auto * ring = (ggml_moe_og_ring *) (intptr_t) ring_i;

    const int n_ids = (int) ggml_nelements(begin_slots);

    // S6: record true main-stream arrival timestamp BEFORE waiting on ev_up_done.
    k_moe_og_exact_mark_arrive<<<1, 1, 0, ctx.stream()>>>((unsigned long long *) ctrl->data + 9);
    CUDA_CHECK(cudaGetLastError());

    // B4: require matching open pipelined BEGIN on THIS context; advance pending_begin to dst for WAIT_DOWN.
    moe_og_exact_ctx_state * st = exact_find_state(&ctx);
    GGML_ASSERT(st != nullptr && st->pending && st->up_pending && st->ev_up_done != nullptr &&
                st->pending_begin == begin_slots && st->pending_row == row && st->pending_layer == layer);
    CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), st->ev_up_done, 0));
    st->up_pending    = false;
    st->pending_begin = dst;

    k_moe_og_exact_finish_up<<<1, GGML_MOE_OG_MAX_IDS, 0, ctx.stream()>>>(
            (const int32_t *) begin_slots->data,
            n_ids,
            n_slots,
            (const unsigned long long *) ctrl->data,
            ring,
            (int32_t *) dst->data);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_moe_og_exact_wait_down(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    // Joins ev_done (phase 1 down slices complete) and runs final verification + counter update.
    ggml_cuda_moe_og_exact_wait(ctx, dst);
}

// ===================================================================================================
// Verify-Aware MTP Multi-Row Lookup & Temporary Staging (Review Section 9, op_mode == 6)
// ===================================================================================================
// Runs synchronously on ctx.stream() for multi-row verify batches (2..6 rows on Nano, n_ids <= 64).
// Publishes all raw route IDs with GGML_MOE_OG_REC_VERIFY so the host planner:
//   - Protects every active expert across all rows
//   - Permanently admits guaranteed row-0 misses and multi-row reused misses via ClassLRU
//   - Stages single-row speculative-only misses into temporary tail slots [n_slots, n_slots + vstage_slots)
//     with ZERO permanent eviction and ZERO map mutation, returning resolved slots in rec->out_slots[].
// Because layer L's MUL_MAT_ID completes on ctx.stream() before layer L+1 starts, temporary staging
// slots are released deterministically after their last reader inside CUDA graph capture.

__launch_bounds__(GGML_MOE_OG_MAX_IDS, 4)
static __global__ void k_moe_og_exact_verify_publish(
        const int32_t * __restrict__ ids,
        int n_ids,
        int n_used,
        int n_guaranteed,
        const int32_t * __restrict__ map_base,
        int row,
        int n_expert,
        int n_slots,
        unsigned long long * ctrl,
        ggml_moe_og_ring * ring,
        int layer,
        int32_t * __restrict__ out,
        unsigned long long timeout_ns) {
    __shared__ unsigned long long s_seq;

    const int t = threadIdx.x;
    const int32_t * map_row = map_base + (size_t) row * n_expert;

    const int e = t < n_ids ? ids[t] : -1;
    const bool valid = e >= 0 && e < n_expert;
    const int slot0 = valid ? exact_ld_volatile_i32((const int *) (map_row + e)) : -1;
    const bool active = valid && slot0 >= 0;
    const int miss = __syncthreads_or(active && slot0 >= n_slots);

    if (t == 0) {
        const unsigned long long seq = ctrl[0] + 1ULL;
        ctrl[0] = seq;
        ctrl[1] = seq;
        s_seq   = seq;

        ggml_moe_og_rec * rec = &ring->rec[seq % GGML_MOE_OG_RING];
        *(volatile unsigned long long *) &rec->seq = 0ULL;
        __threadfence_system();
        rec->layer   = layer;
        rec->n_ids   = n_ids;
        rec->n_used  = n_used;
        rec->need    = miss ? 1 : 0;
        rec->row          = row;
        rec->n_slots      = n_slots;
        rec->flags        = GGML_MOE_OG_REC_VERIFY;
        rec->n_guaranteed = n_guaranteed;
    }
    __syncthreads();

    const unsigned long long seq = s_seq;
    if (t < n_ids) {
        // Preserve ALL raw IDs verbatim (never mask hits to -1) so row_mask / row_count are exact.
        ring->rec[seq % GGML_MOE_OG_RING].ids[t] = active ? e : -1;
    }
    __threadfence_system();
    __syncthreads();

    if (t == 0) {
        ggml_moe_og_rec * rec = &ring->rec[seq % GGML_MOE_OG_RING];
        *(volatile unsigned long long *) &rec->seq   = seq;
        *(volatile unsigned long long *) &ring->last = seq;
        __threadfence_system();

        unsigned long long state = 0ULL;
        if (miss) {
            state = 1ULL;
            const unsigned long long t0 = exact_now_ns();
            while (exact_ld_acquire_sys_u64((const unsigned long long *) &rec->done) != seq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                __nanosleep(256);
#endif
                if (timeout_ns > 0ULL && exact_now_ns() - t0 > timeout_ns) {
                    if (*(volatile unsigned long long *) &ring->error == 0ULL) {
                        *(volatile unsigned long long *) &ring->error = seq;
                    }
                    __threadfence_system();
                    state = 2ULL;
                    break;
                }
            }
            __threadfence_system();
        }
        ctrl[2] = state;
    }

    if (!miss && t < n_ids) {
        out[t] = active ? slot0 : -1;
    }
}

__launch_bounds__(128, 4)
static __global__ void k_moe_og_exact_verify_apply(
        const int32_t * __restrict__ ids,
        int n_ids,
        int32_t * map_base,
        int row,
        int n_expert,
        int n_slots,
        const unsigned long long * __restrict__ ctrl,
        ggml_moe_og_ring * ring,
        int32_t * __restrict__ out) {
    __shared__ unsigned long long s_copy[GGML_MOE_OG_MAX_COPY * 3];
    __shared__ int s_upd[GGML_MOE_OG_MAX_UPD * 2];
    __shared__ int s_out[GGML_MOE_OG_MAX_IDS];
    __shared__ int s_n_copy;
    __shared__ int s_n_upd;
    __shared__ int s_has_out;
    __shared__ int s_max_slot;

    const unsigned long long state = ctrl[2];
    if (state == 0ULL) {
        return; // all hits already emitted by k_moe_og_exact_verify_publish
    }

    const unsigned long long seq = ctrl[1];
    const ggml_moe_og_rec * rec = &ring->rec[seq % GGML_MOE_OG_RING];
    const int t = threadIdx.x;

    if (state == 1ULL) {
        if (t == 0) {
            s_n_copy   = max(0, min(rec->n_copy, GGML_MOE_OG_MAX_COPY));
            s_n_upd    = max(0, min(rec->n_upd,  GGML_MOE_OG_MAX_UPD));
            s_has_out  = rec->has_out_slots;
            s_max_slot = n_slots + (int) ring->vstage_slots;
        }
        __syncthreads();

        const int n_copy = s_n_copy;
        const unsigned long long * c64 = (const unsigned long long *) rec->copy;
        for (int i = t; i < n_copy * 3; i += blockDim.x) {
            s_copy[i] = c64[i];
        }
        if (blockIdx.x == 0) {
            const int n_upd = s_n_upd;
            const int * u32 = (const int *) rec->upd;
            for (int i = t; i < n_upd * 2; i += blockDim.x) {
                s_upd[i] = u32[i];
            }
            if (s_has_out != 0 && t < n_ids) {
                s_out[t] = rec->out_slots[t];
            }
        }
        __syncthreads();

        const size_t step = (size_t) gridDim.x * blockDim.x;
        const size_t i0   = (size_t) blockIdx.x * blockDim.x + t;
        for (int c = 0; c < n_copy; ++c) {
            const char * src   = (const char *) (uintptr_t) s_copy[3 * c + 0];
            char       * dst   = (char *)       (uintptr_t) s_copy[3 * c + 1];
            const size_t bytes = (size_t)                   s_copy[3 * c + 2];
            if ((((uintptr_t) src | (uintptr_t) dst | bytes) & 15u) == 0u) {
                const int4 * __restrict__ s4 = (const int4 *) src;
                int4       * __restrict__ d4 = (int4 *)       dst;
                const size_t n16 = bytes >> 4;
                size_t i = i0;
                for (; n16 > 3 * step && i < n16 - 3 * step; i += 4 * step) {
                    const int4 v0 = exact_ldcs_i4(s4 + i);
                    const int4 v1 = exact_ldcs_i4(s4 + i + step);
                    const int4 v2 = exact_ldcs_i4(s4 + i + 2 * step);
                    const int4 v3 = exact_ldcs_i4(s4 + i + 3 * step);
                    d4[i]            = v0;
                    d4[i + step]     = v1;
                    d4[i + 2 * step] = v2;
                    d4[i + 3 * step] = v3;
                }
                for (; n16 > step && i < n16 - step; i += 2 * step) {
                    const int4 v0 = exact_ldcs_i4(s4 + i);
                    const int4 v1 = exact_ldcs_i4(s4 + i + step);
                    d4[i]        = v0;
                    d4[i + step] = v1;
                }
                for (; i < n16; i += step) {
                    d4[i] = exact_ldcs_i4(s4 + i);
                }
            } else {
                for (size_t i = i0; i < bytes; i += step) {
                    dst[i] = src[i];
                }
            }
        }

        if (blockIdx.x == 0) {
            const int n_upd = s_n_upd;
            for (int u = t; u < n_upd; u += blockDim.x) {
                map_base[s_upd[2 * u]] = s_upd[2 * u + 1]; // permanent admissions/evictions only
            }
            __syncthreads();
            // B2: validate EVERY active verify route against its resolved slot & staging ownership BEFORE clamping.
            int bad_r = 0;
            int out_v = -1;
            if (t < n_ids) {
                const int e = ids[t];
                const bool valid = e >= 0 && e < n_expert;
                const int map_slot = valid ? map_base[(size_t) row * n_expert + e] : -1;
                const bool active = valid && map_slot >= 0;
                if (s_has_out != 0) {
                    const int slot = s_out[t];
                    if (!active) {
                        if (slot >= 0) { bad_r = 1; }
                        out_v = -1;
                    } else if (slot >= 0 && slot < n_slots) {
                        if (map_slot != slot || s_n_copy <= 0) { bad_r = 1; }
                        out_v = slot;
                    } else if (slot >= n_slots && slot < s_max_slot) {
                        if (s_n_copy <= 0 || map_slot < n_slots) { bad_r = 1; }
                        out_v = slot;
                    } else {
                        bad_r = 1;
                        out_v = 0;
                    }
                } else {
                    if (active) {
                        if (map_slot < 0 || map_slot >= n_slots || s_n_copy <= 0) {
                            bad_r = 1;
                            out_v = 0;
                        } else {
                            out_v = map_slot;
                        }
                    } else {
                        out_v = -1;
                    }
                }
            }
            const int n_bad = __syncthreads_count(bad_r);
            if (t == 0 && n_bad > 0) {
                if (*(volatile unsigned long long *) &ring->error == 0ULL) {
                    *(volatile unsigned long long *) &ring->error = seq;
                }
                __threadfence_system();
            }
            if (t < n_ids) {
                out[t] = out_v;
            }
        }
        return;
    }

    // state == 2ULL (timeout): emit safe in-range fallback slots; ring->error aborts at result boundary.
    if (blockIdx.x == 0 && t < n_ids) {
        const int e = ids[t];
        int slot = -1;
        if (e >= 0 && e < n_expert) {
            slot = map_base[(size_t) row * n_expert + e];
            if (slot >= n_slots) {
                slot = 0;
            }
        }
        out[t] = slot;
    }
}

void ggml_cuda_moe_og_exact_verify(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ids  = dst->src[0];
    ggml_tensor       * map  = dst->src[1];
    ggml_tensor       * ctrl = dst->src[2];

    const int32_t * p = (const int32_t *) dst->op_params;
    const int row          = p[0];
    const int layer        = p[1];
    const int n_slots      = p[2];
    const int n_used       = p[3];
    const int timeout_ms   = p[4];
    const int n_guaranteed = p[8] > 0 ? p[8] : 1;
    int64_t ring_i = 0;
    memcpy(&ring_i, p + 6, sizeof(ring_i));
    auto * ring = (ggml_moe_og_ring *) (intptr_t) ring_i;

    const int n_ids    = (int) ggml_nelements(ids);
    const int n_expert = (int) map->ne[0];
    const unsigned long long timeout_ns = (unsigned long long) (timeout_ms > 0 ? timeout_ms : 10000) * 1000000ULL;

    // Defense-in-depth: join any stray pending exact-PF copy stream owned by THIS context before mutating map/bank.
    if (moe_og_exact_ctx_state * st = exact_find_state(&ctx)) {
        if (st->pending && st->ev_done != nullptr) {
            CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), st->ev_done, 0));
            st->pending       = false;
            st->up_pending    = false;
            st->pending_row   = -1;
            st->pending_layer = -1;
            st->pending_begin = nullptr;
        }
    }

    k_moe_og_exact_verify_publish<<<1, GGML_MOE_OG_MAX_IDS, 0, ctx.stream()>>>(
            (const int32_t *) ids->data,
            n_ids,
            n_used,
            n_guaranteed,
            (const int32_t *) map->data,
            row,
            n_expert,
            n_slots,
            (unsigned long long *) ctrl->data,
            ring,
            layer,
            (int32_t *) dst->data,
            timeout_ns);
    CUDA_CHECK(cudaGetLastError());

    k_moe_og_exact_verify_apply<<<32, 128, 0, ctx.stream()>>>(
            (const int32_t *) ids->data,
            n_ids,
            (int32_t *) map->data,
            row,
            n_expert,
            n_slots,
            (const unsigned long long *) ctrl->data,
            ring,
            (int32_t *) dst->data);
    CUDA_CHECK(cudaGetLastError());
}
