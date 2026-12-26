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
//   - Projection-level pipelining (LLAMA_NANO_EXACT_PF_PROJ=1): when EXACT_BEGIN receives down_bank as src[3], the copy phase splits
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
#include "moe-sparse-down-copy.cuh"
#include "ggml-backend-impl.h"
#include "ggml-moe-onegraph.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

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

static __device__ __forceinline__ unsigned long long exact_ld_relaxed_sys_u64(const unsigned long long * p) {
    unsigned long long v;
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    v = *(const volatile unsigned long long *) p;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
#else
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
#endif
    return v;
}

struct moe_og_exact_banks {
    int n_banks;
    unsigned long long base[3];
    unsigned long long stride[3];
    int max_slots[3];
    int is_down[3];
    int orig_k[3]; // op->src[3+k] slot index: 0=down, 1=up, 2=gate
};

static __device__ __forceinline__ bool exact_dev_row_in_mask(int r, unsigned long long mask0, unsigned long long mask1) {
    if ((mask0 | mask1) == 0ULL) {
        return true;
    }
    if (r < 0 || r >= 128) {
        return false;
    }
    return (((r < 64 ? mask0 : mask1) >> (r & 63)) & 1ULL) != 0ULL;
}

// Cooperative 64-thread pre-mutation validator for wire updates & pooled inverse ownership (Blocker #2):
//   - unique in-bounds wire update keys inside this layer's bank group
//   - every permanent fill (v < n_slots) matches a planned miss of this layer & targets a distinct slot
//   - every eviction (v >= n_slots) invalidates a pre-update resident owner of a filled slot
//   - every pre-existing pooled owner in map_base of any filled slot is explicitly invalidated in s_upd[]
static __device__ __forceinline__ int exact_validate_updates_and_owners_block(
        const int32_t * map_base,
        int row,
        int n_rows,
        int n_expert,
        int n_slots,
        const int * s_upd,
        int n_upd,
        const int * s_miss_exp,
        const int * s_miss_slot,
        int n_misses_u,
        unsigned long long gmask0,
        unsigned long long gmask1,
        int * s_pfill,
        int * s_evict_k) {
    const int t = threadIdx.x;
    const int map_total = n_rows * n_expert;
    int local_bad = 0;

    // 1. Validate bounds, group membership, non-negative values, and unique wire update keys.
    for (int u = t; u < n_upd; u += blockDim.x) {
        const int k = s_upd[2 * u];
        const int v = s_upd[2 * u + 1];
        if (k < 0 || k >= map_total || v < 0) {
            local_bad = 1;
            break;
        }
        const int r = k / n_expert;
        if (!exact_dev_row_in_mask(r, gmask0, gmask1)) {
            local_bad = 1;
            break;
        }
        for (int u2 = u + 1; u2 < n_upd; ++u2) {
            if (s_upd[2 * u2] == k) {
                local_bad = 1;
                break;
            }
        }
        if (local_bad) {
            break;
        }
        if (v < n_slots) {
            const int e = k - r * n_expert;
            bool match_miss = false;
            if (r == row) {
                for (int m = 0; m < n_misses_u; ++m) {
                    if (s_miss_exp[m] == e && s_miss_slot[m] == v) {
                        match_miss = true;
                        break;
                    }
                }
            }
            if (!match_miss) {
                local_bad = 1;
                break;
            }
            for (int u2 = u + 1; u2 < n_upd; ++u2) {
                if (s_upd[2 * u2 + 1] == v) {
                    local_bad = 1;
                    break;
                }
            }
        } else {
            const int old_s = map_base[k];
            if (old_s < 0 || old_s >= n_slots) {
                local_bad = 1;
                break;
            }
        }
        if (local_bad) {
            break;
        }
    }
    if (__syncthreads_or(local_bad) != 0) {
        return 0;
    }

    // 2. Verify every permanent miss has a matching fill update & collect permanent fill slots + evicted keys.
    __shared__ int s_n_pfill;
    __shared__ int s_n_evict;
    __shared__ unsigned long long s_bloom;
    __shared__ int s_hdr_bad;
    if (t == 0) {
        int np = 0, ne = 0, hbad = 0;
        unsigned long long bl = 0ULL;
        for (int u = 0; u < n_upd; ++u) {
            const int k = s_upd[2 * u];
            const int v = s_upd[2 * u + 1];
            if (v < n_slots) {
                if (np < GGML_MOE_OG_MAX_IDS) {
                    s_pfill[np++] = v;
                    bl |= (1ULL << (v & 63));
                } else {
                    hbad = 1;
                }
            } else {
                if (ne < GGML_MOE_OG_MAX_UPD) {
                    s_evict_k[ne++] = k;
                } else {
                    hbad = 1;
                }
            }
        }
        for (int m = 0; m < n_misses_u && !hbad; ++m) {
            if (s_miss_slot[m] < n_slots) {
                const int want_k = row * n_expert + s_miss_exp[m];
                bool found = false;
                for (int u = 0; u < n_upd; ++u) {
                    if (s_upd[2 * u] == want_k && s_upd[2 * u + 1] == s_miss_slot[m]) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    hbad = 1;
                }
            }
        }
        for (int ei = 0; ei < ne && !hbad; ++ei) {
            const int old_s = map_base[s_evict_k[ei]];
            bool filled = false;
            for (int j = 0; j < np; ++j) {
                if (s_pfill[j] == old_s) {
                    filled = true;
                    break;
                }
            }
            if (!filled) {
                hbad = 1;
            }
        }
        s_n_pfill = np;
        s_n_evict = ne;
        s_bloom   = bl;
        s_hdr_bad = hbad;
    }
    __syncthreads();
    if (s_hdr_bad != 0) {
        return 0;
    }

    // 3. Scan map_base across all rows in this layer's bank group: every displaced pre-update owner MUST be evicted.
    const int n_pfill = s_n_pfill;
    const int n_evict = s_n_evict;
    const unsigned long long bloom = s_bloom;
    if (n_pfill > 0) {
        for (int r = 0; r < n_rows && !local_bad; ++r) {
            if (!exact_dev_row_in_mask(r, gmask0, gmask1)) {
                continue;
            }
            const int base = r * n_expert;
            for (int e = t; e < n_expert; e += blockDim.x) {
                const int old_s = map_base[base + e];
                if (old_s < 0 || old_s >= n_slots || ((bloom >> (old_s & 63)) & 1ULL) == 0ULL) {
                    continue;
                }
                bool hits_fill = false;
                for (int j = 0; j < n_pfill; ++j) {
                    if (s_pfill[j] == old_s) {
                        hits_fill = true;
                        break;
                    }
                }
                if (!hits_fill) {
                    continue;
                }
                const int old_k = base + e;
                bool evicted = false;
                for (int ei = 0; ei < n_evict; ++ei) {
                    if (s_evict_k[ei] == old_k) {
                        evicted = true;
                        break;
                    }
                }
                if (!evicted) {
                    local_bad = 1;
                    break;
                }
            }
        }
    }
    return __syncthreads_or(local_bad) == 0 ? 1 : 0;
}

// Cooperative single-block (64-thread) validator for complete, non-overlapping copy span coverage and
// fail-closed source identity across every planned missing destination slot and projection bank.
// Should-Fix #4: parallelized across all 64 CTA threads using shared atomicOr coverage masks and a
// division-free multiply-add fast path for single-slot descriptors (b == stride).
static __device__ __forceinline__ void exact_validate_copy_descs_block(
        const unsigned long long * s_copy,
        int n_copy,
        const int * s_miss_exp,
        const int * s_miss_slot,
        int n_misses_u,
        int max_valid_slot,
        const moe_og_exact_banks & banks,
        const ggml_moe_og_exact_layer_meta * layer_meta,
        const ggml_moe_og_ram_sources * ram,
        unsigned long long seq,
        int proj_pipe,
        int * s_cov_ok,
        unsigned long long * s_exp_up_bytes,
        unsigned long long * s_exp_dn_bytes) {
    __shared__ unsigned long long s_cov[3];
    __shared__ int s_meta_ok;
    const int t = threadIdx.x;

    if (t < 3) {
        s_cov[t] = 0ULL;
    }
    if (t == 0) {
        bool mok = (n_misses_u > 0 && n_misses_u <= GGML_MOE_OG_MAX_IDS) &&
                   (n_copy > 0 && n_copy <= GGML_MOE_OG_MAX_COPY) &&
                   (banks.n_banks > 0 && banks.n_banks <= 3) &&
                   (layer_meta != nullptr);
        if (mok) {
            for (int bi = 0; bi < banks.n_banks; ++bi) {
                const int k = banks.orig_k[bi];
                if (k < 0 || k >= 3 || banks.stride[bi] == 0ULL) {
                    mok = false;
                    break;
                }
                const uint32_t smode = layer_meta->src_mode[k];
                if (smode == GGML_MOE_OG_EXACT_SRC_DIRECT) {
                    if (layer_meta->host_base[k] == 0ULL || layer_meta->host_stride[k] == 0ULL) {
                        mok = false;
                        break;
                    }
                } else if (smode != GGML_MOE_OG_EXACT_SRC_RAM) {
                    mok = false; // fail-closed on GGML_MOE_OG_EXACT_SRC_NONE or unknown mode
                    break;
                }
            }
        }
        s_meta_ok = mok ? 1 : 0;
    }
    __syncthreads();
    if (s_meta_ok == 0) {
        if (t == 0) {
            *s_cov_ok       = 0;
            *s_exp_up_bytes = 0ULL;
            *s_exp_dn_bytes = 0ULL;
        }
        __syncthreads();
        return;
    }

    int local_bad = 0;
    // 1. Parallel miss bounds & uniqueness check.
    for (int m = t; m < n_misses_u; m += blockDim.x) {
        const int sl = s_miss_slot[m];
        const int ex = s_miss_exp[m];
        if (sl < 0 || sl >= max_valid_slot || ex < 0) {
            local_bad = 1;
            break;
        }
        for (int k = m + 1; k < n_misses_u; ++k) {
            if (s_miss_slot[k] == sl || s_miss_exp[k] == ex) {
                local_bad = 1;
                break;
            }
        }
        if (local_bad) {
            break;
        }
    }

    // 2. Parallel descriptor span validation, pairwise non-overlap, bank/slot/source identity & coverage mask.
    for (int c = t; c < n_copy && !local_bad; c += blockDim.x) {
        const unsigned long long s = s_copy[3 * c + 0];
        const unsigned long long d = s_copy[3 * c + 1];
        const unsigned long long b = s_copy[3 * c + 2];
        if (s == 0ULL || d == 0ULL || b == 0ULL || s + b <= s || d + b <= d) {
            local_bad = 1;
            break;
        }
        const unsigned long long s_e = s + b;
        const unsigned long long d_e = d + b;
        for (int j = c + 1; j < n_copy; ++j) {
            const unsigned long long sj = s_copy[3 * j + 0];
            const unsigned long long dj = s_copy[3 * j + 1];
            const unsigned long long bj = s_copy[3 * j + 2];
            if (sj == 0ULL || dj == 0ULL || bj == 0ULL || sj + bj <= sj || dj + bj <= dj) {
                local_bad = 1;
                break;
            }
            if ((s < sj + bj && sj < s_e) || (d < dj + bj && dj < d_e)) {
                local_bad = 1;
                break;
            }
        }
        if (local_bad) {
            break;
        }

        int b_hit = -1;
        for (int bi = 0; bi < banks.n_banks; ++bi) {
            const unsigned long long blo = banks.base[bi];
            const unsigned long long bhi = blo + (unsigned long long) banks.max_slots[bi] * banks.stride[bi];
            if (d >= blo && d_e <= bhi) {
                b_hit = bi;
                break;
            }
        }
        if (b_hit < 0) {
            local_bad = 1;
            break;
        }

        const unsigned long long blo     = banks.base[b_hit];
        const unsigned long long stride  = banks.stride[b_hit];
        const int orig_k                 = banks.orig_k[b_hit];
        const uint32_t smode             = layer_meta->src_mode[orig_k];
        const unsigned long long hbase   = layer_meta->host_base[orig_k];
        const unsigned long long hstride = layer_meta->host_stride[orig_k];

        if (b == stride) {
            // Common single-slot descriptor fast path: zero 64-bit divisions or modulos.
            int m_hit = -1;
            for (int m = 0; m < n_misses_u; ++m) {
                if (blo + (unsigned long long) s_miss_slot[m] * stride == d) {
                    m_hit = m;
                    break;
                }
            }
            if (m_hit < 0) {
                local_bad = 1; // misaligned or wrong-slot copy
                break;
            }
            if (smode == GGML_MOE_OG_EXACT_SRC_DIRECT) {
                const unsigned long long exp_src = hbase + (unsigned long long) s_miss_exp[m_hit] * hstride;
                if (s != exp_src) {
                    local_bad = 1; // swapped projection or wrong expert source
                    break;
                }
            } else if (exact_ld_relaxed_sys_u64((const unsigned long long *) &ram->seq) != seq ||
                       exact_ld_relaxed_sys_u64((const unsigned long long *) &ram->src[m_hit][orig_k]) != s) {
                local_bad = 1;
                break;
            }
            const unsigned long long bit = 1ULL << m_hit;
            if ((atomicOr(&s_cov[b_hit], bit) & bit) != 0ULL) {
                local_bad = 1; // duplicate coverage
                break;
            }
        } else {
            // General coalesced multi-slot descriptor path.
            const unsigned long long off = d - blo;
            if (smode != GGML_MOE_OG_EXACT_SRC_DIRECT || (off % stride) != 0ULL || (b % stride) != 0ULL) {
                local_bad = 1;
                break;
            }
            const unsigned long long slot0 = off / stride;
            const unsigned long long k_run = b / stride;
            if (k_run == 0ULL || slot0 + k_run > (unsigned long long) banks.max_slots[b_hit]) {
                local_bad = 1;
                break;
            }
            for (unsigned long long j = 0ULL; j < k_run; ++j) {
                const int sl = (int) (slot0 + j);
                int m_hit = -1;
                for (int m = 0; m < n_misses_u; ++m) {
                    if (s_miss_slot[m] == sl) {
                        m_hit = m;
                        break;
                    }
                }
                if (m_hit < 0) {
                    local_bad = 1; // wrong-slot or extra copy
                    break;
                }
                if (smode == GGML_MOE_OG_EXACT_SRC_DIRECT) {
                    const unsigned long long exp_src = hbase + (unsigned long long) s_miss_exp[m_hit] * hstride;
                    if (s + j * stride != exp_src) {
                        local_bad = 1; // swapped projection or wrong expert source
                        break;
                    }
                }
                const unsigned long long bit = 1ULL << m_hit;
                if ((atomicOr(&s_cov[b_hit], bit) & bit) != 0ULL) {
                    local_bad = 1; // duplicate coverage
                    break;
                }
            }
        }
    }

    const int any_bad = __syncthreads_or(local_bad);
    if (t == 0) {
        bool ok = (any_bad == 0);
        unsigned long long exp_up = 0ULL;
        unsigned long long exp_dn = 0ULL;
        int n_up_banks = 0;
        int n_dn_banks = 0;
        if (ok) {
            const unsigned long long want_mask = (n_misses_u == 64) ? ~0ULL : ((1ULL << n_misses_u) - 1ULL);
            for (int bi = 0; bi < banks.n_banks; ++bi) {
                if (s_cov[bi] != want_mask) {
                    ok = false;
                }
                if (banks.is_down[bi] != 0) {
                    n_dn_banks++;
                    exp_dn += (unsigned long long) n_misses_u * banks.stride[bi];
                } else {
                    n_up_banks++;
                    exp_up += (unsigned long long) n_misses_u * banks.stride[bi];
                }
            }
            if (proj_pipe != 0 && (n_up_banks == 0 || n_dn_banks == 0)) {
                ok = false;
            }
        }
        *s_cov_ok       = ok ? 1 : 0;
        *s_exp_up_bytes = exp_up;
        *s_exp_dn_bytes = exp_dn;
    }
    __syncthreads();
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

static __device__ __forceinline__ unsigned long long exact_now_ticks() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return (unsigned long long) clock64();
#else
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
}

// Should-Fix #3: convert cycle-counter deltas (HIP/MUSA clock64(), clock_khz = cycles/ms) to nanoseconds
// without 64-bit multiplication overflow. On CUDA (%globaltimer), compiles to a zero-cost passthrough.
static __device__ __forceinline__ unsigned long long exact_ticks_to_ns(
        unsigned long long delta_ticks,
        unsigned long long clock_khz) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    const unsigned long long khz = clock_khz > 0ULL ? clock_khz : 1500000ULL;
    const unsigned long long q   = delta_ticks / khz;
    const unsigned long long r   = delta_ticks % khz;
    return q * 1000000ULL + (r * 1000000ULL) / khz;
#else
    (void) clock_khz;
    return delta_ticks;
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
        int n_rows,
        int n_expert,
        int n_slots,
        unsigned long long * ctrl,
        ggml_moe_og_ring * ring,
        int layer,
        int32_t * __restrict__ begin_slots,
        unsigned long long timeout_ticks,
        unsigned long long clock_khz,
        moe_og_exact_banks banks,
        int proj_pipe,
        int profile_on) {
    __shared__ int s_ids[GGML_MOE_OG_MAX_IDS];
    __shared__ int s_upd[GGML_MOE_OG_MAX_UPD * 2];
    __shared__ unsigned long long s_copy[GGML_MOE_OG_MAX_COPY * 3];
    __shared__ int s_resolved[GGML_MOE_OG_MAX_IDS];
    __shared__ int s_miss_tmp[GGML_MOE_OG_MAX_IDS];
    __shared__ int s_miss_exp[GGML_MOE_OG_MAX_IDS];
    __shared__ int s_miss_slot[GGML_MOE_OG_MAX_IDS];
    __shared__ int s_pfill[GGML_MOE_OG_MAX_IDS];
    __shared__ int s_evict_k[GGML_MOE_OG_MAX_UPD];
    __shared__ unsigned long long s_seq;
    __shared__ unsigned long long s_state;
    __shared__ unsigned long long s_exp_up_bytes;
    __shared__ unsigned long long s_exp_dn_bytes;
    __shared__ int s_n_upd;
    __shared__ int s_n_copy_rx;
    __shared__ int s_cov_ok;
    __shared__ int s_plan_ok;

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
        const unsigned long long t_begin = profile_on ? exact_now_ticks() : 0ULL;
        const unsigned long long seq = ctrl[GGML_MOE_OG_CTRL_SEQ_CTR] + 1ULL;
        ctrl[GGML_MOE_OG_CTRL_SEQ_CTR] = seq;
        ctrl[GGML_MOE_OG_CTRL_SEQ]     = seq;
        ctrl[GGML_MOE_OG_CTRL_T_BEGIN] = t_begin;
        s_seq          = seq;
        s_n_upd        = 0;
        s_n_copy_rx    = 0;
        s_state        = 0ULL;
        s_cov_ok       = 0;
        s_plan_ok      = 0;
        s_exp_up_bytes = 0ULL;
        s_exp_dn_bytes = 0ULL;

        ggml_moe_og_rec * rec = &ring->rec[seq % GGML_MOE_OG_RING];
        *(volatile unsigned long long *) &rec->seq = 0ULL;
        __threadfence_system();
        rec->layer   = layer;
        rec->n_ids   = n_ids;
        rec->n_used  = n_used;
        rec->need    = miss;
        rec->row     = row;
        rec->n_slots = n_slots;
        if (ring->exact_ext_ptr != 0ULL) {
            ggml_moe_og_exact_ext * ext = (ggml_moe_og_exact_ext *) (uintptr_t) ring->exact_ext_ptr;
            const unsigned long long rslot = seq % GGML_MOE_OG_RING;
            ext->rec[rslot].flags         = GGML_MOE_OG_REC_EXACT;
            ext->rec[rslot].n_guaranteed  = 0;
            ext->rec[rslot].n_skip_prefix = 0;
        }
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
            const unsigned long long t_now = profile_on ? exact_now_ticks() : 0ULL;
            ctrl[GGML_MOE_OG_CTRL_STATE]      = 0ULL;
            ctrl[GGML_MOE_OG_CTRL_UP_VERDICT] = 0ULL;
            ctrl[GGML_MOE_OG_CTRL_T_UP_DONE]  = t_now;
            ctrl[GGML_MOE_OG_CTRL_T_CPDONE]   = t_now;
            ctrl[GGML_MOE_OG_CTRL_N_MISS]     = 0ULL;
            ctrl[GGML_MOE_OG_CTRL_N_BAD_PLAN] = 0ULL;
            ctrl[GGML_MOE_OG_CTRL_DESCS]      = 0ULL;
            ctrl[GGML_MOE_OG_CTRL_BYTES_CP]   = 0ULL;
            ctrl[GGML_MOE_OG_CTRL_UP_COV]     = 0ULL;
            ctrl[GGML_MOE_OG_CTRL_EXP_UP]     = 0ULL;
            ctrl[GGML_MOE_OG_CTRL_EXP_DN]     = 0ULL;
            ctrl[GGML_MOE_OG_CTRL_CTA_P0]     = 0ULL;
            ctrl[GGML_MOE_OG_CTRL_CTA_P1]     = 0ULL;
            ctrl[GGML_MOE_OG_CTRL_DN_VERDICT] = 0ULL;
            ctrl[GGML_MOE_OG_CTRL_DN_COV]     = 0ULL;
            if (st != nullptr) {
                st->layers_begun   += 1ULL;
                st->layers_all_hit += 1ULL;
                st->cache_hits     += (uint64_t) n_hits_u;
            }
        } else {
            state = 1ULL;
            const unsigned long long t_spin0 = (timeout_ticks > 0ULL || profile_on) ? exact_now_ticks() : 0ULL;
            while (exact_ld_acquire_sys_u64((const unsigned long long *) &rec->done) != seq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                __nanosleep(256);
#endif
                if (timeout_ticks > 0ULL && exact_now_ticks() - t_spin0 > timeout_ticks) {
                    if (*(volatile unsigned long long *) &ring->error == 0ULL) {
                        *(volatile unsigned long long *) &ring->error = seq;
                    }
                    __threadfence_system();
                    state = 2ULL;
                    break;
                }
            }
            // Should-Fix #4: exact_ld_acquire_sys_u64 already emits ld.acquire.sys.global.u64 on sm_70+ CUDA
            // (and __threadfence_system() on pre-Volta/HIP/MUSA); subsequent response reads use ld.relaxed.sys.
            const unsigned long long t_spin1 = profile_on ? exact_now_ticks() : 0ULL;
            s_state     = state;
            s_n_upd     = state == 1ULL ? max(0, min(exact_ld_relaxed_sys_i32(&rec->n_upd),  GGML_MOE_OG_MAX_UPD))  : 0;
            s_n_copy_rx = state == 1ULL ? max(0, min(exact_ld_relaxed_sys_i32(&rec->n_copy), GGML_MOE_OG_MAX_COPY)) : 0;
            ctrl[GGML_MOE_OG_CTRL_STATE]      = state;
            ctrl[GGML_MOE_OG_CTRL_UP_VERDICT] = 2ULL; // fail-closed until phase-0 / whole-expert copy verifies up coverage
            ctrl[GGML_MOE_OG_CTRL_N_MISS]     = (unsigned long long) (uint32_t) n_misses_u; // immutable after plan
            ctrl[GGML_MOE_OG_CTRL_N_BAD_PLAN] = 0ULL;
            ctrl[GGML_MOE_OG_CTRL_DESCS]      = 0ULL;
            ctrl[GGML_MOE_OG_CTRL_BYTES_CP]   = 0ULL;
            ctrl[GGML_MOE_OG_CTRL_UP_COV]     = 0ULL;
            ctrl[GGML_MOE_OG_CTRL_EXP_UP]     = 0ULL;
            ctrl[GGML_MOE_OG_CTRL_EXP_DN]     = 0ULL;
            ctrl[GGML_MOE_OG_CTRL_CTA_P0]     = 0ULL;
            ctrl[GGML_MOE_OG_CTRL_CTA_P1]     = 0ULL;
            ctrl[GGML_MOE_OG_CTRL_DN_VERDICT] = 2ULL; // fail-closed until phase-1 / whole-expert copy verifies down coverage
            ctrl[GGML_MOE_OG_CTRL_DN_COV]     = 0ULL;
            if (st != nullptr) {
                st->layers_begun     += 1ULL;
                st->layers_with_miss += 1ULL;
                st->cache_hits       += (uint64_t) n_hits_u;
                st->misses           += (uint64_t) n_misses_u;
                if (profile_on && t_spin1 >= t_spin0) {
                    st->plan_wait_ns += (uint64_t) exact_ticks_to_ns(t_spin1 - t_spin0, clock_khz);
                }
                if (state == 2ULL) {
                    st->errors += 1ULL;
                }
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

    const int n_upd  = s_n_upd;
    const int n_copy = s_n_copy_rx;
    if (s_state == 1ULL) {
        const ggml_moe_og_rec * rec = &ring->rec[seq % GGML_MOE_OG_RING];
        if (n_upd > 0) {
            const int * u32 = (const int *) rec->upd;
            for (int i = t; i < n_upd * 2; i += blockDim.x) {
                s_upd[i] = exact_ld_relaxed_sys_i32(u32 + i);
            }
        }
        if (n_copy > 0) {
            const unsigned long long * c64 = (const unsigned long long *) rec->copy;
            for (int i = t; i < n_copy * 3; i += blockDim.x) {
                s_copy[i] = exact_ld_relaxed_sys_u64(c64 + i);
            }
        }
        __syncthreads();
    }

    // Blocker #2/#3: resolve EVERY active route against map_base overlaid with s_upd[] BEFORE mutating
    // map_base: require unchanged active hits, distinct slots for distinct active experts across hits+misses,
    // unique wire update keys, explicit invalidation of displaced pooled owners, and fail-closed copy/source coverage.
    int raw_slot = -1;
    int route_bad = 0;
    if (t < n_ids && active) {
        raw_slot = slot0;
        if (s_state == 1ULL) {
            const int my_key = row * n_expert + e;
            for (int u = 0; u < n_upd; ++u) {
                if (s_upd[2 * u] == my_key) {
                    raw_slot = s_upd[2 * u + 1];
                }
            }
            if (slot0 < n_slots && raw_slot != slot0) {
                route_bad = 1; // active hit cannot be evicted or moved
            }
        }
    }
    const bool unresolved = (t < n_ids) && active && (raw_slot < 0 || raw_slot >= n_slots);
    if (unresolved) {
        route_bad = 1;
    }
    s_resolved[t] = (t < n_ids && active) ? raw_slot : -1;
    s_miss_tmp[t] = (first_occ && slot0 >= n_slots) ? raw_slot : -2;
    __syncthreads();
    if (t < n_ids && active && s_state == 1ULL) {
        for (int j = 0; j < n_ids; ++j) {
            if (s_ids[j] == e) {
                if (s_resolved[j] != raw_slot) {
                    route_bad = 1;
                    break;
                }
            } else if (s_ids[j] >= 0 && s_resolved[j] == raw_slot) {
                route_bad = 1; // live-hit collision or miss-miss collision
                break;
            }
        }
    }
    const int n_bad_u = __syncthreads_count(first_occ && (unresolved || route_bad != 0));

    if (t == 0) {
        int nm = 0;
        for (int i = 0; i < n_ids && nm < GGML_MOE_OG_MAX_IDS; ++i) {
            if (s_miss_tmp[i] != -2) {
                s_miss_exp[nm]  = s_ids[i];
                s_miss_slot[nm] = s_miss_tmp[i];
                nm++;
            }
        }
    }
    __syncthreads();

    const ggml_moe_og_exact_ext * ext = (const ggml_moe_og_exact_ext *) (uintptr_t) ring->exact_ext_ptr;
    const ggml_moe_og_exact_layer_meta * layer_meta =
            (ext != nullptr && layer >= 0 && layer < GGML_MOE_OG_PF_MAX_LAYERS) ? &ext->layers[layer] : nullptr;
    const unsigned long long gmask0 = layer_meta != nullptr ? layer_meta->group_row_mask[0] : 0ULL;
    const unsigned long long gmask1 = layer_meta != nullptr ? layer_meta->group_row_mask[1] : 0ULL;

    int upd_ok = 0;
    if (s_state == 1ULL && n_bad_u == 0 && layer_meta != nullptr) {
        upd_ok = exact_validate_updates_and_owners_block(
                map_base, row, n_rows, n_expert, n_slots,
                s_upd, n_upd, s_miss_exp, s_miss_slot, n_misses_u,
                gmask0, gmask1, s_pfill, s_evict_k);
    }

    if (s_state == 1ULL && n_bad_u == 0 && upd_ok != 0) {
        exact_validate_copy_descs_block(
                s_copy, n_copy, s_miss_exp, s_miss_slot, n_misses_u, n_slots, banks, layer_meta,
                &ext->ram[seq % GGML_MOE_OG_RING], seq, proj_pipe,
                &s_cov_ok, &s_exp_up_bytes, &s_exp_dn_bytes);
    }

    if (t == 0) {
        const bool ok = (s_state == 1ULL && n_bad_u == 0 && upd_ok != 0 && s_cov_ok != 0);
        s_plan_ok = ok ? 1 : 0;
        if (!ok) {
            if (*(volatile unsigned long long *) &ring->error == 0ULL) {
                *(volatile unsigned long long *) &ring->error = seq;
            }
            __threadfence_system();
            ggml_moe_og_exact_stats * st = (ggml_moe_og_exact_stats *) (uintptr_t) ring->exact_stats_ptr;
            if (s_state == 1ULL && st != nullptr) {
                st->errors += 1ULL;
            }
            ctrl[GGML_MOE_OG_CTRL_STATE]      = 2ULL; // abort k_moe_og_exact_copy and mark error for finish
            ctrl[GGML_MOE_OG_CTRL_UP_VERDICT] = 2ULL;
            ctrl[GGML_MOE_OG_CTRL_DN_VERDICT] = 2ULL;
            ctrl[GGML_MOE_OG_CTRL_N_BAD_PLAN] = (unsigned long long) (uint32_t) (n_bad_u > 0 ? n_bad_u : n_misses_u);
            ctrl[GGML_MOE_OG_CTRL_UP_COV]     = 0ULL;
            ctrl[GGML_MOE_OG_CTRL_DN_COV]     = 0ULL;
            ctrl[GGML_MOE_OG_CTRL_EXP_UP]     = s_exp_up_bytes;
            ctrl[GGML_MOE_OG_CTRL_EXP_DN]     = s_exp_dn_bytes;
        } else {
            ctrl[GGML_MOE_OG_CTRL_N_BAD_PLAN] = 0ULL;
            ctrl[GGML_MOE_OG_CTRL_UP_COV]     = 0ULL;
            ctrl[GGML_MOE_OG_CTRL_DN_COV]     = 0ULL;
            ctrl[GGML_MOE_OG_CTRL_EXP_UP]     = s_exp_up_bytes;
            ctrl[GGML_MOE_OG_CTRL_EXP_DN]     = s_exp_dn_bytes;
            // Record copy-phase start timestamp right before k_moe_og_exact_copy launches (only when profiling).
            ctrl[GGML_MOE_OG_CTRL_T_CPDONE]   = profile_on ? exact_now_ticks() : 0ULL;
        }
    }
    __syncthreads();

    if (s_plan_ok != 0 && n_upd > 0) {
        for (int u = t; u < n_upd; u += blockDim.x) {
            map_base[s_upd[2 * u]] = s_upd[2 * u + 1]; // validated in-bounds distinct keys
        }
        __syncthreads();
    }

    if (t < n_ids) {
        int slot = -1;
        if (active) {
            if (s_plan_ok != 0) {
                slot = raw_slot;
            } else {
                slot = (slot0 >= 0 && slot0 < n_slots) ? slot0 : 0; // safe fallback; ring->error aborts at boundary
            }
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
        int phase,
        int profile_on,
        unsigned long long clock_khz,
        const ggml_cuda_msd_cm_table * cm_tab) {
    __shared__ unsigned long long s_copy[GGML_MOE_OG_MAX_COPY * 3];
    __shared__ int s_n_copy;

    const unsigned long long state = ctrl[GGML_MOE_OG_CTRL_STATE];
    if (state != 1ULL) {
        return; // all hits (0) or plan error/timeout (2): exit immediately, zero PCIe traffic
    }
    if (phase == 1 && ctrl[GGML_MOE_OG_CTRL_UP_VERDICT] != 1ULL) {
        return; // phase 0 failed before ev_up_done: skip phase 1 cleanly (dn_verdict stays 2)
    }

    const unsigned long long seq = ctrl[GGML_MOE_OG_CTRL_SEQ];
    const ggml_moe_og_rec * rec = &ring->rec[seq % GGML_MOE_OG_RING];
    const int t = threadIdx.x;

    if (t == 0) {
        s_n_copy = max(0, min(exact_ld_relaxed_sys_i32(&rec->n_copy), GGML_MOE_OG_MAX_COPY));
    }
    __syncthreads();

    const int n_copy = s_n_copy;
    const unsigned long long * c64 = (const unsigned long long *) rec->copy;
    for (int i = t; i < n_copy * 3; i += blockDim.x) {
        s_copy[i] = exact_ld_relaxed_sys_u64(c64 + i);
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

        if (ggml_cuda_msd_cm_copy(cm_tab, (const uint8_t *) src, (uint8_t *) dst, bytes, blockIdx.x, gridDim.x)) {
            continue;
        }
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
        // Separate per-phase CTA counters (ctrl[CTA_P0] vs ctrl[CTA_P1]) never share storage with ctrl[N_MISS].
        unsigned long long * cta_done_ptr = (phase == 1)
                ? (ctrl + GGML_MOE_OG_CTRL_CTA_P1)
                : (ctrl + GGML_MOE_OG_CTRL_CTA_P0);
        const unsigned long long prev = atomicAdd(cta_done_ptr, 1ULL);
        if (prev + 1ULL == (unsigned long long) gridDim.x) {
            const unsigned long long t_done   = profile_on ? exact_now_ticks() : 0ULL;
            const unsigned long long n_miss_l = ctrl[GGML_MOE_OG_CTRL_N_MISS];
            ggml_moe_og_exact_stats * st = (ggml_moe_og_exact_stats *) (uintptr_t) ring->exact_stats_ptr;
            if (phase == 0) {
                // Phase 0 (up/gate) finished BEFORE ev_up_done: publish immutable up_verdict & up_cov.
                // Never writes ctrl[STATE]; phase 1 and finish_up only read these immutable fields after ev_up_done.
                const unsigned long long exp_up = ctrl[GGML_MOE_OG_CTRL_EXP_UP];
                const bool up_ok = (phase_descs > 0ULL && exp_up > 0ULL && phase_bytes == exp_up && n_miss_l > 0ULL);
                ctrl[GGML_MOE_OG_CTRL_T_UP_DONE]  = t_done;
                ctrl[GGML_MOE_OG_CTRL_DESCS]      = phase_descs;
                ctrl[GGML_MOE_OG_CTRL_BYTES_CP]   = phase_bytes;
                ctrl[GGML_MOE_OG_CTRL_UP_COV]     = up_ok ? n_miss_l : 0ULL;
                ctrl[GGML_MOE_OG_CTRL_UP_VERDICT] = up_ok ? 1ULL : 2ULL;
                if (!up_ok) {
                    if (*(volatile unsigned long long *) &ring->error == 0ULL) {
                        *(volatile unsigned long long *) &ring->error = seq;
                    }
                    __threadfence_system();
                }
                __threadfence();
                if (st != nullptr && phase_bytes > 0ULL) {
                    st->copied_descs += (uint64_t) phase_descs;
                    st->copied_bytes += (uint64_t) phase_bytes;
                }
            } else {
                // Phase -1 (whole expert) or Phase 1 (down): validate independent down (or whole-expert)
                // physical coverage using phase-1 exclusive storage (ZERO writes to WAIT_UP fields).
                const unsigned long long t_start = ctrl[GGML_MOE_OG_CTRL_T_CPDONE];
                ctrl[GGML_MOE_OG_CTRL_T_CPDONE] = t_done;
                const unsigned long long layer_descs = (phase == 1 ? ctrl[GGML_MOE_OG_CTRL_DESCS]    : 0ULL) + phase_descs;
                const unsigned long long layer_bytes = (phase == 1 ? ctrl[GGML_MOE_OG_CTRL_BYTES_CP] : 0ULL) + phase_bytes;
                ctrl[GGML_MOE_OG_CTRL_DESCS]    = layer_descs;
                ctrl[GGML_MOE_OG_CTRL_BYTES_CP] = layer_bytes;
                unsigned long long completed_experts = 0ULL;
                if (phase == 1) {
                    const unsigned long long exp_dn = ctrl[GGML_MOE_OG_CTRL_EXP_DN];
                    const bool dn_ok = (phase_descs > 0ULL && exp_dn > 0ULL && phase_bytes == exp_dn && n_miss_l > 0ULL);
                    const unsigned long long up_cov = ctrl[GGML_MOE_OG_CTRL_UP_COV]; // immutable after ev_up_done
                    const unsigned long long dn_cov = dn_ok ? n_miss_l : 0ULL;
                    ctrl[GGML_MOE_OG_CTRL_DN_COV]     = dn_cov;
                    ctrl[GGML_MOE_OG_CTRL_DN_VERDICT] = dn_ok ? 1ULL : 2ULL;
                    completed_experts = (up_cov == n_miss_l && dn_cov == n_miss_l) ? n_miss_l : 0ULL;
                } else {
                    const unsigned long long exp_all = ctrl[GGML_MOE_OG_CTRL_EXP_UP] + ctrl[GGML_MOE_OG_CTRL_EXP_DN];
                    const bool all_ok = (phase_descs > 0ULL && exp_all > 0ULL && phase_bytes == exp_all && n_miss_l > 0ULL);
                    completed_experts = all_ok ? n_miss_l : 0ULL;
                    ctrl[GGML_MOE_OG_CTRL_UP_COV]     = completed_experts;
                    ctrl[GGML_MOE_OG_CTRL_DN_COV]     = completed_experts;
                    ctrl[GGML_MOE_OG_CTRL_UP_VERDICT] = all_ok ? 1ULL : 2ULL;
                    ctrl[GGML_MOE_OG_CTRL_DN_VERDICT] = all_ok ? 1ULL : 2ULL;
                }
                if (completed_experts != n_miss_l) {
                    if (*(volatile unsigned long long *) &ring->error == 0ULL) {
                        *(volatile unsigned long long *) &ring->error = seq;
                    }
                    __threadfence_system();
                }
                __threadfence();
                if (st != nullptr) {
                    if (phase_bytes > 0ULL) {
                        st->copied_descs += (uint64_t) phase_descs;
                        st->copied_bytes += (uint64_t) phase_bytes;
                    }
                    if (completed_experts > 0ULL) {
                        st->copied_experts += (uint64_t) completed_experts;
                    }
                    if (profile_on && t_done >= t_start) {
                        st->copy_ns += (uint64_t) exact_ticks_to_ns(t_done - t_start, clock_khz);
                    }
                }
            }
        }
    }
}

// S6/SF3: optional 1-thread arrival marker launched ONLY when LLAMA_NANO_EXACT_PF_PROFILE=1.
__launch_bounds__(1, 1)
static __global__ void k_moe_og_exact_mark_arrive(unsigned long long * dst_ts) {
    *dst_ts = exact_now_ticks();
}

// Kernel 3a (on main compute stream, immediately after cudaStreamWaitEvent(ev_up_done) in pipelined mode):
//   - Copies resolved slot indices begin_slots -> up_slots so up_exps overlaps with down_exps copy.
//   - Reads ONLY immutable fields published before ev_up_done (ctrl[UP_VERDICT], ctrl[N_MISS], ctrl[N_BAD_PLAN],
//     ctrl[UP_COV]); NEVER reads or writes any phase-1 down-copy storage or shared stats struct.
//   - Records main-stream-only ctrl[T_JOIN_UP] when profile_on != 0 (consumed by finish AFTER ev_done).
__launch_bounds__(GGML_MOE_OG_MAX_IDS, 4)
static __global__ void k_moe_og_exact_finish_up(
        const int32_t * __restrict__ begin_slots,
        int n_ids,
        int n_slots,
        unsigned long long * __restrict__ ctrl,
        int32_t * __restrict__ up_slots,
        int is_sync_lowered,
        int profile_on) {
    const int t = threadIdx.x;
    const unsigned long long up_verdict = ctrl[GGML_MOE_OG_CTRL_UP_VERDICT];
    const unsigned long long n_miss_l   = ctrl[GGML_MOE_OG_CTRL_N_MISS];
    const unsigned long long n_bad_plan = ctrl[GGML_MOE_OG_CTRL_N_BAD_PLAN];
    const unsigned long long up_cov     = ctrl[GGML_MOE_OG_CTRL_UP_COV];
    const bool up_valid = (up_verdict == 0ULL) ||
            (up_verdict == 1ULL && n_bad_plan == 0ULL && up_cov == n_miss_l && n_miss_l > 0ULL);
    if (t < n_ids) {
        int s = begin_slots[t];
        if (!up_valid && s >= 0) {
            s = 0; // safe in-range fallback; ring->error already set pre-ev_up_done and finalized at WAIT_DOWN
        } else if (s >= n_slots) {
            s = 0;
        }
        up_slots[t] = s;
    }
    if (t == 0 && profile_on != 0 && is_sync_lowered == 0) {
        ctrl[GGML_MOE_OG_CTRL_T_JOIN_UP] = exact_now_ticks();
    }
}

// Kernel 3 (on main compute stream, immediately after cudaStreamWaitEvent(ev_done)):
//   - Strictly ordered after BOTH copy(phase=1) (via ev_done) and finish_up (same main stream).
//   - Combines plan_state, up_verdict, and dn_verdict, finalizes ctrl[STATE]=2 on failure, verifies full
//     physical copy coverage before crediting exact_hits, and records all profiling stats without races.
__launch_bounds__(GGML_MOE_OG_MAX_IDS, 4)
static __global__ void k_moe_og_exact_finish(
        const int32_t * __restrict__ begin_slots,
        int n_ids,
        int n_slots,
        unsigned long long * __restrict__ ctrl,
        ggml_moe_og_ring * ring,
        int32_t * __restrict__ wait_slots,
        int is_wait_down,
        int is_sync_lowered,
        int profile_on,
        unsigned long long clock_khz) {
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
        const unsigned long long t_join      = (profile_on != 0 && is_sync_lowered == 0) ? exact_now_ticks() : 0ULL;
        const unsigned long long seq         = ctrl[GGML_MOE_OG_CTRL_SEQ];
        const unsigned long long plan_state  = ctrl[GGML_MOE_OG_CTRL_STATE];
        const unsigned long long up_verdict  = ctrl[GGML_MOE_OG_CTRL_UP_VERDICT];
        const unsigned long long dn_verdict  = ctrl[GGML_MOE_OG_CTRL_DN_VERDICT];
        const unsigned long long t_up_done   = ctrl[GGML_MOE_OG_CTRL_T_UP_DONE];
        const unsigned long long t_begin     = ctrl[GGML_MOE_OG_CTRL_T_BEGIN];
        const unsigned long long t_cpdone    = ctrl[GGML_MOE_OG_CTRL_T_CPDONE];
        const unsigned long long n_miss_l    = ctrl[GGML_MOE_OG_CTRL_N_MISS];
        const unsigned long long n_bad_plan  = ctrl[GGML_MOE_OG_CTRL_N_BAD_PLAN];
        const unsigned long long t_arrive_up = ctrl[GGML_MOE_OG_CTRL_T_ARRIVE_UP];
        const unsigned long long t_arrive_dn = ctrl[GGML_MOE_OG_CTRL_T_ARRIVE_DN];
        const unsigned long long t_join_up   = ctrl[GGML_MOE_OG_CTRL_T_JOIN_UP];
        const unsigned long long layer_descs = ctrl[GGML_MOE_OG_CTRL_DESCS];
        const unsigned long long layer_bytes = ctrl[GGML_MOE_OG_CTRL_BYTES_CP];
        const unsigned long long up_cov      = ctrl[GGML_MOE_OG_CTRL_UP_COV];
        const unsigned long long dn_cov      = ctrl[GGML_MOE_OG_CTRL_DN_COV];
        const unsigned long long exp_all     = ctrl[GGML_MOE_OG_CTRL_EXP_UP] + ctrl[GGML_MOE_OG_CTRL_EXP_DN];
        const bool had_miss = (plan_state == 1ULL || n_miss_l > 0ULL);
        const bool cov_incomplete = had_miss &&
                (up_verdict != 1ULL || dn_verdict != 1ULL ||
                 up_cov != n_miss_l || dn_cov != n_miss_l ||
                 layer_descs == 0ULL || exp_all == 0ULL || layer_bytes != exp_all);
        const bool failed = (plan_state == 2ULL || up_verdict == 2ULL || dn_verdict == 2ULL ||
                             n_bad_plan > 0ULL || n_bad_fin > 0 || cov_incomplete);
        if (failed) {
            ctrl[GGML_MOE_OG_CTRL_STATE] = 2ULL; // post-ev_done finalization (strictly ordered after WAIT_UP & copy)
            if (*(volatile unsigned long long *) &ring->error == 0ULL) {
                *(volatile unsigned long long *) &ring->error = seq;
            }
            __threadfence_system();
        }
        ggml_moe_og_exact_stats * st = (ggml_moe_og_exact_stats *) (uintptr_t) ring->exact_stats_ptr;
        if (st != nullptr) {
            if (is_wait_down != 0 && profile_on != 0 && is_sync_lowered == 0 &&
                    up_verdict == 1ULL && n_bad_plan == 0ULL && up_cov == n_miss_l && n_miss_l > 0ULL) {
                if (t_arrive_up >= t_up_done) {
                    st->up_ready_before_wait += 1ULL;
                } else {
                    st->up_waited_layers += 1ULL;
                    if (t_join_up > t_arrive_up) {
                        st->up_wait_stall_ns += (uint64_t) exact_ticks_to_ns(t_join_up - t_arrive_up, clock_khz);
                    }
                }
            }
            if (profile_on != 0 && is_sync_lowered == 0 && t_arrive_dn >= t_begin) {
                st->overlap_window_ns += (uint64_t) exact_ticks_to_ns(t_arrive_dn - t_begin, clock_khz);
            }
            if (failed) {
                const unsigned long long n_unres = n_bad_plan > 0ULL
                        ? n_bad_plan
                        : (n_bad_fin > 0 ? (unsigned long long) n_bad_fin : n_miss_l);
                st->still_missing += (uint64_t) n_unres;
                if (plan_state != 2ULL) {
                    st->errors += 1ULL;
                }
            } else if (plan_state == 1ULL) {
                st->exact_hits += (uint64_t) n_miss_l;
                if (profile_on != 0 && is_sync_lowered == 0) {
                    if (t_arrive_dn >= t_cpdone) {
                        st->ready_before_wait += 1ULL;
                    } else {
                        st->waited_layers += 1ULL;
                        if (t_join > t_arrive_dn) {
                            st->wait_stall_ns += (uint64_t) exact_ticks_to_ns(t_join - t_arrive_dn, clock_khz);
                        }
                    }
                }
            }
        }
    }
}

namespace {

// B4 + S4 + SF3: per-CUDA-backend-context ownership of the exact copy stream, events, pending join token,
// active-graph flag, and per-graph-key node-priority registry (zero device-global or process-wide mutable state).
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
    std::unordered_set<uint64_t> prio_graph_keys;
};

static std::mutex g_exact_mu;
static std::unordered_map<const ggml_backend_cuda_context *, std::unique_ptr<moe_og_exact_ctx_state>> g_exact_ctxs;
static std::atomic<unsigned long long> g_exact_clock_khz[GGML_CUDA_MAX_DEVICES] = {};

static bool exact_profile_enabled() {
    const char * e = std::getenv("LLAMA_NANO_EXACT_PF_PROFILE");
    return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
}

// Should-Fix #3: cached per-device clock rate in kHz (cycles/ms) for cycle-counter backends (HIP/MUSA).
// Returns 0 on CUDA where %globaltimer already reports nanoseconds directly (0 driver queries).
static unsigned long long exact_device_clock_khz(int device) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return 1500000ULL;
    }
    const unsigned long long cached = g_exact_clock_khz[device].load(std::memory_order_relaxed);
    if (cached > 0ULL) {
        return cached;
    }
    int clock_khz = 0;
    if (cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, device) != cudaSuccess || clock_khz <= 0) {
        (void) cudaGetLastError();
        clock_khz = 1500000; // 1.5 GHz fallback when clock attribute is unavailable
    }
    g_exact_clock_khz[device].store((unsigned long long) clock_khz, std::memory_order_relaxed);
    return (unsigned long long) clock_khz;
#else
    GGML_UNUSED(device);
    (void) g_exact_clock_khz;
    return 0ULL;
#endif
}

static unsigned long long exact_timeout_ticks(int device, int timeout_ms) {
    const unsigned long long ms = (unsigned long long) (timeout_ms > 0 ? timeout_ms : 10000);
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return ms * exact_device_clock_khz(device); // ms * (cycles/ms) = cycles
#else
    GGML_UNUSED(device);
    return ms * 1000000ULL; // nanoseconds (%globaltimer)
#endif
}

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
    (void) exact_device_clock_khz(ctx.device);
#if defined(GGML_USE_MUSA)
    CUDA_CHECK(cudaStreamCreateWithFlags(&fresh->stream, cudaStreamNonBlocking));
#else
    int lo = 0, hi = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    CUDA_CHECK(cudaStreamCreateWithPriority(&fresh->stream, cudaStreamNonBlocking, hi));
#endif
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
        if (node != nullptr && node->op == GGML_OP_MOE_OG_SLOTS) {
            const int32_t * p = (const int32_t *) node->op_params;
            if (p[5] == GGML_MOE_OG_MODE_EXACT_BEGIN && (p[8] & GGML_MOE_OG_EXACT_FLAG_SYNC_LOWERED) == 0) {
                return true;
            }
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

void ggml_cuda_moe_og_exact_mark_graph_key(const ggml_backend_cuda_context * ctx, uint64_t graph_key, bool has_exact) {
    if (ctx == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_exact_mu);
    const auto it = g_exact_ctxs.find(ctx);
    if (it == g_exact_ctxs.end() || it->second == nullptr) {
        return;
    }
    if (has_exact) {
        it->second->prio_graph_keys.insert(graph_key);
    } else {
        it->second->prio_graph_keys.erase(graph_key);
    }
}

bool ggml_cuda_moe_og_exact_graph_key_has_prio(const ggml_backend_cuda_context * ctx, uint64_t graph_key) {
    if (ctx == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_exact_mu);
    const auto it = g_exact_ctxs.find(ctx);
    return it != g_exact_ctxs.end() && it->second != nullptr && it->second->prio_graph_keys.count(graph_key) != 0;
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

static bool exact_extract_banks(const ggml_tensor * dst, int min_slots, bool proj_pipe, moe_og_exact_banks & out) {
    memset(&out, 0, sizeof(out));
    for (int k = 0; k < 3; ++k) {
        const ggml_tensor * b = dst->src[3 + k];
        if (b == nullptr) {
            continue;
        }
        if (b->data == nullptr || ggml_nbytes(b) == 0 || b->ne[3] != 1) {
            return false;
        }
        unsigned long long stride = 0ULL;
        int max_slots = 0;
        if (b->ne[2] >= min_slots && b->nb[2] > 0 && (size_t) b->ne[2] * b->nb[2] <= ggml_nbytes(b)) {
            stride    = (unsigned long long) b->nb[2];
            max_slots = (int) b->ne[2];
        } else if (b->ne[2] == 1 && b->ne[1] >= min_slots && b->nb[1] > 0 && (size_t) b->ne[1] * b->nb[1] <= ggml_nbytes(b)) {
            stride    = (unsigned long long) b->nb[1];
            max_slots = (int) b->ne[1];
        } else {
            return false;
        }
        const unsigned long long base = (unsigned long long) (uintptr_t) b->data;
        const unsigned long long total = (unsigned long long) max_slots * stride;
        if (base == 0ULL || base + total <= base) {
            return false;
        }
        for (int j = 0; j < out.n_banks; ++j) {
            const unsigned long long jlo = out.base[j];
            const unsigned long long jhi = jlo + (unsigned long long) out.max_slots[j] * out.stride[j];
            if (base < jhi && jlo < base + total) {
                return false; // overlapping projection banks
            }
        }
        out.base[out.n_banks]      = base;
        out.stride[out.n_banks]    = stride;
        out.max_slots[out.n_banks] = max_slots;
        out.is_down[out.n_banks]   = (k == 0) ? 1 : 0;
        out.orig_k[out.n_banks]    = k;
        out.n_banks++;
    }
    if (out.n_banks <= 0) {
        return false;
    }
    if (proj_pipe) {
        int n_up = 0, n_dn = 0;
        for (int j = 0; j < out.n_banks; ++j) {
            if (out.is_down[j] != 0) { n_dn++; } else { n_up++; }
        }
        if (n_up == 0 || n_dn == 0) {
            return false;
        }
    }
    return true;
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
    const bool sync_lowered = (p[8] & GGML_MOE_OG_EXACT_FLAG_SYNC_LOWERED) != 0;
    const bool proj_pipe    = !sync_lowered && ((p[8] & GGML_MOE_OG_EXACT_FLAG_PROJ_PIPE) != 0);
    int64_t ring_i = 0;
    memcpy(&ring_i, p + 6, sizeof(ring_i));
    auto * ring = (ggml_moe_og_ring *) (intptr_t) ring_i;

    const int n_ids    = (int) ggml_nelements(ids);
    const int n_expert = (int) map->ne[0];
    const int n_rows   = (int) map->ne[1];
    const unsigned long long clock_khz     = exact_device_clock_khz(ctx.device);
    const unsigned long long timeout_ticks = exact_timeout_ticks(ctx.device, timeout_ms);
    const int profile_on = exact_profile_enabled() ? 1 : 0;

    moe_og_exact_banks banks = {};
    GGML_ASSERT(exact_extract_banks(dst, n_slots, proj_pipe, banks));

    // Blocker #4: when the scheduler split this overlap interval across backend graphs (or callback_eval),
    // execute whole-expert lookup + copy synchronously on ctx.stream() with zero pending copy-stream state
    // so subsequent split graphs and captured replays never depend on lost host pending tokens.
    if (sync_lowered) {
        if (moe_og_exact_ctx_state * st_prev = exact_find_state(&ctx)) {
            if (st_prev->pending && st_prev->ev_done != nullptr) {
                CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), st_prev->ev_done, 0));
                st_prev->pending       = false;
                st_prev->up_pending    = false;
                st_prev->pending_row   = -1;
                st_prev->pending_layer = -1;
                st_prev->pending_begin = nullptr;
            }
        }
        k_moe_og_exact_plan<<<1, GGML_MOE_OG_MAX_IDS, 0, ctx.stream()>>>(
                (const int32_t *) ids->data,
                n_ids,
                n_used,
                (int32_t *) map->data,
                row,
                n_rows,
                n_expert,
                n_slots,
                (unsigned long long *) ctrl->data,
                ring,
                layer,
                (int32_t *) dst->data,
                timeout_ticks,
                clock_khz,
                banks,
                /*proj_pipe=*/0,
                profile_on);
        CUDA_CHECK(cudaGetLastError());

        const int n_blocks = exact_copy_blocks();
        k_moe_og_exact_copy<<<n_blocks, 128, 0, ctx.stream()>>>(
                (unsigned long long *) ctrl->data, ring, 0ULL, 0ULL, -1, profile_on, clock_khz, ggml_cuda_moe_sparse_down_cm_table(ctx.device));
        CUDA_CHECK(cudaGetLastError());
        return;
    }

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
            n_rows,
            n_expert,
            n_slots,
            (unsigned long long *) ctrl->data,
            ring,
            layer,
            (int32_t *) dst->data,
            timeout_ticks,
            clock_khz,
            banks,
            proj_pipe ? 1 : 0,
            profile_on);
    CUDA_CHECK(cudaGetLastError());

    const int n_blocks = exact_copy_blocks();
    if (proj_pipe) {
        const unsigned long long down_lo = banks.base[0];
        const unsigned long long down_hi = down_lo + (unsigned long long) banks.max_slots[0] * banks.stride[0];
        // Phase 0: copy up/gate slices first and signal ev_up_done so up_exps starts while down_exps still copies.
        k_moe_og_exact_copy<<<n_blocks, 128, 0, st->stream>>>(
                (unsigned long long *) ctrl->data, ring, down_lo, down_hi, 0, profile_on, clock_khz, ggml_cuda_moe_sparse_down_cm_table(ctx.device));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(st->ev_up_done, st->stream));

        // Phase 1: copy down slices and signal ev_done before down_exps consumes them.
        k_moe_og_exact_copy<<<n_blocks, 128, 0, st->stream>>>(
                (unsigned long long *) ctrl->data, ring, down_lo, down_hi, 1, profile_on, clock_khz, ggml_cuda_moe_sparse_down_cm_table(ctx.device));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(st->ev_done, st->stream));
        st->pending       = true;
        st->up_pending    = true;
        st->pending_row   = row;
        st->pending_layer = layer;
        st->pending_begin = dst;
    } else {
        k_moe_og_exact_copy<<<n_blocks, 128, 0, st->stream>>>(
                (unsigned long long *) ctrl->data, ring, 0ULL, 0ULL, -1, profile_on, clock_khz, ggml_cuda_moe_sparse_down_cm_table(ctx.device));
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(st->ev_done, st->stream));
        st->pending       = true;
        st->up_pending    = false;
        st->pending_row   = row;
        st->pending_layer = layer;
        st->pending_begin = dst;
    }
}

static void ggml_cuda_moe_og_exact_wait_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int is_wait_down) {
    const ggml_tensor * begin_slots = dst->src[0];
    ggml_tensor       * ctrl        = dst->src[2];

    const int32_t * p = (const int32_t *) dst->op_params;
    const int row     = p[0];
    const int layer   = p[1];
    const int n_slots = p[2];
    const bool sync_lowered = (p[8] & GGML_MOE_OG_EXACT_FLAG_SYNC_LOWERED) != 0;
    const int profile_on    = exact_profile_enabled() ? 1 : 0;
    int64_t ring_i = 0;
    memcpy(&ring_i, p + 6, sizeof(ring_i));
    auto * ring = (ggml_moe_og_ring *) (intptr_t) ring_i;

    const int n_ids = (int) ggml_nelements(begin_slots);

    if (!sync_lowered) {
        if (profile_on) {
            // S6/SF3: optional pre-wait arrival marker (only launched when LLAMA_NANO_EXACT_PF_PROFILE=1).
            k_moe_og_exact_mark_arrive<<<1, 1, 0, ctx.stream()>>>(
                    (unsigned long long *) ctrl->data + GGML_MOE_OG_CTRL_T_ARRIVE_DN);
            CUDA_CHECK(cudaGetLastError());
        }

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
    }

    const unsigned long long clock_khz = exact_device_clock_khz(ctx.device);
    k_moe_og_exact_finish<<<1, GGML_MOE_OG_MAX_IDS, 0, ctx.stream()>>>(
            (const int32_t *) begin_slots->data,
            n_ids,
            n_slots,
            (unsigned long long *) ctrl->data,
            ring,
            (int32_t *) dst->data,
            is_wait_down,
            sync_lowered ? 1 : 0,
            profile_on,
            clock_khz);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_moe_og_exact_wait(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_moe_og_exact_wait_impl(ctx, dst, /*is_wait_down=*/0);
}

void ggml_cuda_moe_og_exact_wait_up(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * begin_slots = dst->src[0];
    ggml_tensor       * ctrl        = dst->src[2];

    const int32_t * p = (const int32_t *) dst->op_params;
    const int row     = p[0];
    const int layer   = p[1];
    const int n_slots = p[2];
    const bool sync_lowered = (p[8] & GGML_MOE_OG_EXACT_FLAG_SYNC_LOWERED) != 0;
    const int profile_on    = exact_profile_enabled() ? 1 : 0;

    const int n_ids = (int) ggml_nelements(begin_slots);

    if (!sync_lowered) {
        if (profile_on) {
            // S6/SF3: optional pre-wait arrival marker (only launched when LLAMA_NANO_EXACT_PF_PROFILE=1).
            k_moe_og_exact_mark_arrive<<<1, 1, 0, ctx.stream()>>>(
                    (unsigned long long *) ctrl->data + GGML_MOE_OG_CTRL_T_ARRIVE_UP);
            CUDA_CHECK(cudaGetLastError());
        }

        // B4: require matching open pipelined BEGIN on THIS context; advance pending_begin to dst for WAIT_DOWN.
        moe_og_exact_ctx_state * st = exact_find_state(&ctx);
        GGML_ASSERT(st != nullptr && st->pending && st->up_pending && st->ev_up_done != nullptr &&
                    st->pending_begin == begin_slots && st->pending_row == row && st->pending_layer == layer);
        CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), st->ev_up_done, 0));
        st->up_pending    = false;
        st->pending_begin = dst;
    }

    k_moe_og_exact_finish_up<<<1, GGML_MOE_OG_MAX_IDS, 0, ctx.stream()>>>(
            (const int32_t *) begin_slots->data,
            n_ids,
            n_slots,
            (unsigned long long *) ctrl->data,
            (int32_t *) dst->data,
            sync_lowered ? 1 : 0,
            profile_on);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_moe_og_exact_wait_down(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    // Joins ev_done (phase 1 down slices complete) and runs final verification + counter update.
    ggml_cuda_moe_og_exact_wait_impl(ctx, dst, /*is_wait_down=*/1);
}

// ===================================================================================================
// Verify-Aware MTP Multi-Row Lookup & Temporary Staging (Review Section 9, op_mode == 6)
// ===================================================================================================
// Runs synchronously on ctx.stream() for multi-row verify batches (2..6 rows on Nano, n_ids <= 64).
// Publishes all raw route IDs with GGML_MOE_OG_REC_VERIFY so the host planner:
//   - Protects every active expert across all rows
//   - Permanently admits guaranteed row-0 misses and multi-row reused misses via ClassLRU
//   - Stages single-row speculative-only misses into temporary tail slots [n_slots, n_slots + vstage_slots)
//     with ZERO permanent eviction and ZERO map mutation, returning resolved slots in ext->rec[].out_slots[].
// Because layer L's MUL_MAT_ID completes on ctx.stream() before layer L+1 starts, temporary staging
// slots are released deterministically after their last reader inside CUDA graph capture.

__launch_bounds__(GGML_MOE_OG_MAX_IDS, 4)
static __global__ void k_moe_og_exact_verify_publish(
        const int32_t * __restrict__ ids,
        int n_ids,
        int n_used,
        int n_guaranteed,
        int n_skip_prefix,
        int is_replay,
        int32_t * map_base,
        int row,
        int n_rows,
        int n_expert,
        int n_slots,
        unsigned long long * ctrl,
        ggml_moe_og_ring * ring,
        int layer,
        int32_t * __restrict__ out,
        unsigned long long timeout_ticks,
        moe_og_exact_banks banks) {
    __shared__ int s_ids[GGML_MOE_OG_MAX_IDS];
    __shared__ int s_upd[GGML_MOE_OG_MAX_UPD * 2];
    __shared__ unsigned long long s_copy[GGML_MOE_OG_MAX_COPY * 3];
    __shared__ int s_out[GGML_MOE_OG_MAX_IDS];
    __shared__ int s_miss_tmp[GGML_MOE_OG_MAX_IDS];
    __shared__ int s_miss_exp[GGML_MOE_OG_MAX_IDS];
    __shared__ int s_miss_slot[GGML_MOE_OG_MAX_IDS];
    __shared__ int s_pfill[GGML_MOE_OG_MAX_IDS];
    __shared__ int s_evict_k[GGML_MOE_OG_MAX_UPD];
    __shared__ unsigned long long s_seq;
    __shared__ unsigned long long s_state;
    __shared__ unsigned long long s_exp_up_bytes;
    __shared__ unsigned long long s_exp_dn_bytes;
    __shared__ int s_n_upd;
    __shared__ int s_n_copy_rx;
    __shared__ int s_has_out;
    __shared__ int s_max_slot;
    __shared__ int s_cov_ok;
    __shared__ int s_plan_ok;

    const int t = threadIdx.x;
    const int32_t * map_row = map_base + (size_t) row * n_expert;

    const int e = t < n_ids ? ids[t] : -1;
    const bool valid = e >= 0 && e < n_expert;
    const int slot0 = valid ? exact_ld_volatile_i32((const int *) (map_row + e)) : -1;
    const bool active = valid && slot0 >= 0;
    s_ids[t] = active ? e : -1;
    __syncthreads();

    bool first_occ = active;
    if (first_occ) {
        for (int j = 0; j < t; ++j) {
            if (s_ids[j] == e) {
                first_occ = false;
                break;
            }
        }
    }
    const int n_misses_u = __syncthreads_count(first_occ && slot0 >= n_slots);
    const int miss = n_misses_u > 0 ? 1 : 0;

    if (t == 0) {
        const unsigned long long seq = ctrl[0] + 1ULL;
        ctrl[0] = seq;
        ctrl[1] = seq;
        ggml_moe_og_exact_ext * ext = (ggml_moe_og_exact_ext *) (uintptr_t) ring->exact_ext_ptr;
        const bool ext_ok = (ext != nullptr &&
                ring->proto_tag == GGML_MOE_OG_PROTO_TAG_V2 &&
                ext->proto_tag  == GGML_MOE_OG_PROTO_TAG_V2);
        s_seq          = seq;
        s_state        = 0ULL;
        s_n_upd        = 0;
        s_n_copy_rx    = 0;
        s_has_out      = 0;
        s_max_slot     = n_slots + (ext_ok ? (int) ext->vstage_slots : 0);
        s_cov_ok       = 0;
        s_plan_ok      = 0;
        s_exp_up_bytes = 0ULL;
        s_exp_dn_bytes = 0ULL;

        ggml_moe_og_rec * rec = &ring->rec[seq % GGML_MOE_OG_RING];
        *(volatile unsigned long long *) &rec->seq = 0ULL;
        __threadfence_system();
        rec->layer   = layer;
        rec->n_ids   = n_ids;
        rec->n_used  = n_used;
        rec->need    = miss;
        rec->row     = row;
        rec->n_slots = n_slots;
        if (ext_ok) {
            const unsigned long long rslot = seq % GGML_MOE_OG_RING;
            ext->rec[rslot].flags         = GGML_MOE_OG_REC_VERIFY | (is_replay != 0 ? GGML_MOE_OG_REC_REPLAY : 0);
            ext->rec[rslot].n_guaranteed  = n_guaranteed;
            ext->rec[rslot].n_skip_prefix = n_skip_prefix;
        } else {
            if (*(volatile unsigned long long *) &ring->error == 0ULL) {
                *(volatile unsigned long long *) &ring->error = seq;
            }
            __threadfence_system();
        }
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

        const ggml_moe_og_exact_ext * ext = (const ggml_moe_og_exact_ext *) (uintptr_t) ring->exact_ext_ptr;
        const bool ext_ok = (ext != nullptr &&
                ring->proto_tag == GGML_MOE_OG_PROTO_TAG_V2 &&
                ext->proto_tag  == GGML_MOE_OG_PROTO_TAG_V2);
        unsigned long long state = ext_ok ? 0ULL : 2ULL;
        if (miss && ext_ok) {
            state = 1ULL;
            const unsigned long long t0 = timeout_ticks > 0ULL ? exact_now_ticks() : 0ULL;
            while (exact_ld_acquire_sys_u64((const unsigned long long *) &rec->done) != seq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
                __nanosleep(256);
#endif
                if (timeout_ticks > 0ULL && exact_now_ticks() - t0 > timeout_ticks) {
                    if (*(volatile unsigned long long *) &ring->error == 0ULL) {
                        *(volatile unsigned long long *) &ring->error = seq;
                    }
                    __threadfence_system();
                    state = 2ULL;
                    break;
                }
            }
            // Should-Fix #4: exact_ld_acquire_sys_u64 already establishes the system-scope acquire edge on sm_70+ CUDA
            // (and executes __threadfence_system() on pre-Volta/HIP/MUSA); response reads use ld.relaxed.sys.
            s_state     = state;
            s_n_upd     = state == 1ULL ? max(0, min(exact_ld_relaxed_sys_i32(&rec->n_upd),  GGML_MOE_OG_MAX_UPD))  : 0;
            s_n_copy_rx = state == 1ULL ? max(0, min(exact_ld_relaxed_sys_i32(&rec->n_copy), GGML_MOE_OG_MAX_COPY)) : 0;
            s_has_out   = state == 1ULL ? exact_ld_relaxed_sys_i32(&ext->rec[seq % GGML_MOE_OG_RING].has_out_slots) : 0;
        } else if (!ext_ok) {
            s_state = 2ULL;
        }
        ctrl[2] = state;
    }
    __syncthreads();

    if (!miss) {
        if (t < n_ids) {
            out[t] = active ? slot0 : -1;
        }
        return;
    }

    const int n_upd  = s_n_upd;
    const int n_copy = s_n_copy_rx;
    if (s_state == 1ULL) {
        const ggml_moe_og_rec * rec = &ring->rec[seq % GGML_MOE_OG_RING];
        if (n_upd > 0) {
            const int * u32 = (const int *) rec->upd;
            for (int i = t; i < n_upd * 2; i += blockDim.x) {
                s_upd[i] = exact_ld_relaxed_sys_i32(u32 + i);
            }
        }
        if (n_copy > 0) {
            const unsigned long long * c64 = (const unsigned long long *) rec->copy;
            for (int i = t; i < n_copy * 3; i += blockDim.x) {
                s_copy[i] = exact_ld_relaxed_sys_u64(c64 + i);
            }
        }
        if (s_has_out != 0 && t < n_ids) {
            const ggml_moe_og_exact_ext * ext = (const ggml_moe_og_exact_ext *) (uintptr_t) ring->exact_ext_ptr;
            s_out[t] = exact_ld_relaxed_sys_i32(&ext->rec[seq % GGML_MOE_OG_RING].out_slots[t]);
        }
        __syncthreads();
    }

    // Resolve each route against map_base overlaid with s_upd[] + out_slots[] BEFORE mutating map_base.
    int bad_r = 0;
    int resolved_slot = -1;
    if (t < n_ids) {
        int post_map = slot0;
        if (active && s_state == 1ULL) {
            const int my_key = row * n_expert + e;
            for (int u = 0; u < n_upd; ++u) {
                if (s_upd[2 * u] == my_key) {
                    post_map = s_upd[2 * u + 1];
                }
            }
            if (slot0 < n_slots && post_map != slot0) {
                bad_r = 1; // active hit cannot be evicted or remapped
            }
        }
        if (s_state == 1ULL) {
            if (s_has_out != 0) {
                const int sl = s_out[t];
                if (!active) {
                    if (sl >= 0) { bad_r = 1; }
                    resolved_slot = -1;
                } else if (sl >= 0 && sl < n_slots) {
                    if (post_map != sl) { bad_r = 1; }
                    resolved_slot = sl;
                } else if (sl >= n_slots && sl < s_max_slot) {
                    if (post_map < n_slots) { bad_r = 1; }
                    resolved_slot = sl;
                } else {
                    bad_r = 1;
                    resolved_slot = -1;
                }
            } else {
                if (active) {
                    if (post_map < 0 || post_map >= n_slots) {
                        bad_r = 1;
                        resolved_slot = -1;
                    } else {
                        resolved_slot = post_map;
                    }
                } else {
                    resolved_slot = -1;
                }
            }
            if (active && slot0 < n_slots && resolved_slot != slot0) {
                bad_r = 1; // active hit output must keep its pre-update slot
            }
        }
    }
    // Check that identical expert IDs share one slot AND distinct active experts use distinct slots.
    s_miss_tmp[t] = (t < n_ids && active) ? resolved_slot : -2;
    __syncthreads();
    if (t < n_ids && active && s_state == 1ULL) {
        for (int j = 0; j < n_ids; ++j) {
            if (s_ids[j] == e) {
                if (s_miss_tmp[j] != resolved_slot) {
                    bad_r = 1;
                    break;
                }
            } else if (s_ids[j] >= 0 && s_miss_tmp[j] == resolved_slot) {
                bad_r = 1; // live-hit collision or duplicate destination slot across distinct experts
                break;
            }
        }
    }
    const int any_route_bad = __syncthreads_or(bad_r);

    if (t == 0) {
        int nm = 0;
        for (int i = 0; i < n_ids && nm < GGML_MOE_OG_MAX_IDS; ++i) {
            const int ei = s_ids[i];
            if (ei < 0) {
                continue;
            }
            bool first = true;
            for (int j = 0; j < i; ++j) {
                if (s_ids[j] == ei) { first = false; break; }
            }
            if (first && exact_ld_volatile_i32((const int *) (map_row + ei)) >= n_slots) {
                s_miss_exp[nm]  = ei;
                s_miss_slot[nm] = s_miss_tmp[i];
                nm++;
            }
        }
    }
    __syncthreads();

    const ggml_moe_og_exact_ext * ext = (const ggml_moe_og_exact_ext *) (uintptr_t) ring->exact_ext_ptr;
    const ggml_moe_og_exact_layer_meta * layer_meta =
            (ext != nullptr && layer >= 0 && layer < GGML_MOE_OG_PF_MAX_LAYERS) ? &ext->layers[layer] : nullptr;
    const unsigned long long gmask0 = layer_meta != nullptr ? layer_meta->group_row_mask[0] : 0ULL;
    const unsigned long long gmask1 = layer_meta != nullptr ? layer_meta->group_row_mask[1] : 0ULL;

    int upd_ok = 0;
    if (s_state == 1ULL && any_route_bad == 0 && layer_meta != nullptr) {
        upd_ok = exact_validate_updates_and_owners_block(
                map_base, row, n_rows, n_expert, n_slots,
                s_upd, n_upd, s_miss_exp, s_miss_slot, n_misses_u,
                gmask0, gmask1, s_pfill, s_evict_k);
    }

    if (s_state == 1ULL && any_route_bad == 0 && upd_ok != 0) {
        exact_validate_copy_descs_block(
                s_copy, n_copy, s_miss_exp, s_miss_slot, n_misses_u, s_max_slot, banks, layer_meta,
                &ext->ram[seq % GGML_MOE_OG_RING], seq, /*proj_pipe=*/0,
                &s_cov_ok, &s_exp_up_bytes, &s_exp_dn_bytes);
    }

    if (t == 0) {
        const bool ok = (s_state == 1ULL && any_route_bad == 0 && upd_ok != 0 && s_cov_ok != 0);
        s_plan_ok = ok ? 1 : 0;
        if (!ok) {
            if (*(volatile unsigned long long *) &ring->error == 0ULL) {
                *(volatile unsigned long long *) &ring->error = seq;
            }
            __threadfence_system();
            ctrl[2] = 2ULL; // abort k_moe_og_exact_verify_apply (zero bogus copies)
        }
    }
    __syncthreads();

    if (s_plan_ok != 0 && n_upd > 0) {
        for (int u = t; u < n_upd; u += blockDim.x) {
            map_base[s_upd[2 * u]] = s_upd[2 * u + 1];
        }
        __syncthreads();
    }

    if (t < n_ids) {
        if (s_plan_ok != 0) {
            out[t] = active ? resolved_slot : -1;
        } else {
            out[t] = active ? ((slot0 >= 0 && slot0 < n_slots) ? slot0 : 0) : -1;
        }
    }
}

__launch_bounds__(128, 4)
static __global__ void k_moe_og_exact_verify_apply(
        const unsigned long long * __restrict__ ctrl,
        const ggml_moe_og_ring * __restrict__ ring,
        const ggml_cuda_msd_cm_table * cm_tab) {
    __shared__ unsigned long long s_copy[GGML_MOE_OG_MAX_COPY * 3];
    __shared__ int s_n_copy;

    if (ctrl[2] != 1ULL) {
        return; // all hits (0) or error/timeout (2): zero copies
    }

    const unsigned long long seq = ctrl[1];
    const ggml_moe_og_rec * rec = &ring->rec[seq % GGML_MOE_OG_RING];
    const int t = threadIdx.x;

    if (t == 0) {
        s_n_copy = max(0, min(exact_ld_relaxed_sys_i32(&rec->n_copy), GGML_MOE_OG_MAX_COPY));
    }
    __syncthreads();

    const int n_copy = s_n_copy;
    const unsigned long long * c64 = (const unsigned long long *) rec->copy;
    for (int i = t; i < n_copy * 3; i += blockDim.x) {
        s_copy[i] = exact_ld_relaxed_sys_u64(c64 + i);
    }
    __syncthreads();

    const size_t step = (size_t) gridDim.x * blockDim.x;
    const size_t i0   = (size_t) blockIdx.x * blockDim.x + t;
    for (int c = 0; c < n_copy; ++c) {
        const char * src   = (const char *) (uintptr_t) s_copy[3 * c + 0];
        char       * dst   = (char *)       (uintptr_t) s_copy[3 * c + 1];
        const size_t bytes = (size_t)                   s_copy[3 * c + 2];
        if (ggml_cuda_msd_cm_copy(cm_tab, (const uint8_t *) src, (uint8_t *) dst, bytes, blockIdx.x, gridDim.x)) {
            continue;
        }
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
    const int n_guaranteed  = p[8] > 0 ? p[8] : 1;
    const int n_skip_prefix = p[9] & GGML_MOE_OG_VERIFY_META_SKIP_MASK;
    const int is_replay     = (p[9] & GGML_MOE_OG_VERIFY_META_REPLAY_BIT) != 0 ? 1 : 0;
    int64_t ring_i = 0;
    memcpy(&ring_i, p + 6, sizeof(ring_i));
    auto * ring = (ggml_moe_og_ring *) (intptr_t) ring_i;

    const int n_ids    = (int) ggml_nelements(ids);
    const int n_expert = (int) map->ne[0];
    const int n_rows   = (int) map->ne[1];
    const unsigned long long timeout_ticks = exact_timeout_ticks(ctx.device, timeout_ms);

    moe_og_exact_banks banks = {};
    GGML_ASSERT(exact_extract_banks(dst, n_slots, /*proj_pipe=*/false, banks));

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
            n_skip_prefix,
            is_replay,
            (int32_t *) map->data,
            row,
            n_rows,
            n_expert,
            n_slots,
            (unsigned long long *) ctrl->data,
            ring,
            layer,
            (int32_t *) dst->data,
            timeout_ticks,
            banks);
    CUDA_CHECK(cudaGetLastError());

    k_moe_og_exact_verify_apply<<<32, 128, 0, ctx.stream()>>>(
            (const unsigned long long *) ctrl->data,
            ring,
            ggml_cuda_moe_sparse_down_cm_table(ctx.device));
    CUDA_CHECK(cudaGetLastError());
}
