// fork (ONEGRAPH, backlog #101): GPU-anchored MoE expert-cache lookup. See ggml/include/ggml-moe-onegraph.h.
#include "moe-onegraph.cuh"
#include "moe-og-exact.cuh"
#include "moe-sparse-down-copy.cuh"
#include "ggml-backend-impl.h"
#include "ggml-moe-onegraph.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <new>
#include <thread>
#include <utility>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif
#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
#include <intrin.h>
#endif

static inline void og_cpu_pause() {
#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
    _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

static __host__ __device__ __forceinline__ uint64_t og_pf_pack_tag(uint32_t stamp, int layer, int expert) {
    return ((uint64_t) stamp << 32) | ((uint64_t) (layer & 0x3ff) << 22) | (uint64_t) (expert & 0x3fffff);
}

// fork (PFPRIOR): the compute stream revokes the previous owner before publishing a copy, even if that owner's lookup was skipped.
static __device__ __forceinline__ uint32_t og_pf_claim(unsigned long long * ctrl, uint64_t stamp_u, int tail, int layer) {
    volatile uint64_t * owner = (uint64_t *) (uintptr_t) stamp_u + tail;
    if (ctrl[4] >= UINT32_MAX) {
        *owner = 0; // never recycle a stamp while a matching tag could still exist
        return 0;
    }
    const uint32_t stamp = (uint32_t) ++ctrl[4];
    *owner = ((uint64_t) stamp << 16) | (uint64_t) layer;
    return stamp;
}

static __device__ __forceinline__ unsigned long long og_ld_volatile_u64(const unsigned long long * p) {
    unsigned long long v;
    asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

static __device__ __forceinline__ int og_ld_volatile_i32(const int * p) {
    int v;
    asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

static __device__ __forceinline__ unsigned long long og_now_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// kernel 1: one block with at least one thread per route
// fork (ONEGRAPH skip): when skip_w != nullptr, drops low-weight cold routes (not resident and not prefetched)
// on the device before publish/miss using the host SSD-skip rule, up to GGML_MOE_OG_RECORD_IDS routes.
// Joint 2-bucket mode (skip_joint_word != 0): leader (mode 1) ranks both buckets' misses jointly by w_i / bytes_i
// under one shared per-token budget and writes the 80-bit drop mask to ctrl[6..7]; follower (mode 2) applies it.
static __global__ void k_moe_og_publish(const int32_t * __restrict__ ids, int n_ids, int n_used, const int32_t * map_row,
        int row, int n_expert, int n_slots, unsigned long long * ctrl, ggml_moe_og_ring * ring, int layer,
        int32_t * __restrict__ out, unsigned long long timeout_ns,
        const float * __restrict__ skip_w, float skip_budget, int skip_rank_floor, int idle_pf,
        const float * __restrict__ x_latent, int x_n_embd, uint64_t * __restrict__ d_layer_seq,
        int32_t skip_joint_word, const int32_t * __restrict__ partner_ids, const int32_t * __restrict__ partner_map_row,
        int partner_n_slots, float self_bytes, float partner_bytes) {
    static_assert(GGML_MOE_OG_RECORD_IDS <= 80, "joint skip mask fits in ctrl[6] (64b) + ctrl[7] low 16b");
    const int skip_jmode = ggml_moe_og_skip_joint_mode(skip_joint_word);
    __shared__ unsigned long long s_seq;
    __shared__ uint32_t s_pf_stamp;
    __shared__ int s_pf_k;
    __shared__ int s_pf_base;
    __shared__ uint64_t * s_pf_tags;
    __shared__ unsigned s_pf_hits;
    __shared__ unsigned s_pf_misses;
    __shared__ unsigned s_pf_used;
    __shared__ bool s_pf_enabled;
    __shared__ uint32_t s_ppf_stamp;
    __shared__ int s_ppf_k;
    __shared__ uint64_t * s_ppf_tags;
    __shared__ uint64_t s_fdrop_lo;
    __shared__ uint64_t s_fdrop_hi;
    __shared__ uint64_t s_drop_m0;
    __shared__ uint64_t s_drop_m1;
    __shared__ unsigned long long s_n_dropped;
    const int t = threadIdx.x;
    if (t == 0) {
        s_pf_stamp = 0;
        s_pf_k = 0;
        s_pf_base = n_slots;
        s_pf_tags = nullptr;
        s_pf_hits = 0;
        s_pf_misses = 0;
        s_pf_used = 0;
        s_pf_enabled = false;
        s_ppf_stamp = 0;
        s_ppf_k = 0;
        s_ppf_tags = nullptr;
        s_fdrop_lo = 0ULL;
        s_fdrop_hi = 0ULL;
        s_drop_m0 = 0ULL;
        s_drop_m1 = 0ULL;
        s_n_dropped = 0ULL;
        if (skip_jmode == GGML_MOE_OG_SKIP_MODE_FOLLOWER) {
            const unsigned long long f_off = (unsigned long long) ggml_moe_og_skip_partner_row(skip_joint_word);
            const unsigned long long prev_seq = ctrl[0];
            const unsigned long long w_hi = ctrl[7];
            if (prev_seq >= f_off && (w_hi >> 16) == ((prev_seq - f_off) & 0xFFFFFFFFFFFFULL)) {
                s_fdrop_lo = ctrl[6];
                s_fdrop_hi = w_hi & 0xFFFFULL;
            }
        }
        ggml_moe_og_pf_ring * pf = (ggml_moe_og_pf_ring *) (uintptr_t) ring->pf_ring_ptr;
        if (idle_pf && pf) {
            // Immediate doorbell halt signal for idle-window prefetch before miss check or demand copies.
            *(volatile uint64_t *) &pf->demand_doorbell = ctrl[0] + 1ULL;
            __threadfence_system();
        }
        if (pf && og_ld_volatile_u64((const unsigned long long *) &pf->enabled) != 0 &&
                layer >= 0 && layer < GGML_MOE_OG_PF_MAX_LAYERS) {
            s_pf_enabled = true;
            const uint64_t tags_u  = og_ld_volatile_u64((const unsigned long long *) &pf->d_tags_ptr);
            const uint64_t stamp_u = og_ld_volatile_u64((const unsigned long long *) &pf->d_stamp_ptr);
            if (tags_u != 0 && stamp_u != 0) {
                const ggml_moe_og_pf_layer & ly = pf->layers[layer];
                uint64_t * owner = (uint64_t *) (uintptr_t) stamp_u + ly.tail;
                const uint64_t claim = og_ld_volatile_u64((const unsigned long long *) owner);
                const uint32_t stamp = (uint32_t) (claim >> 16);
                if (stamp != 0 && (claim & 0xffff) == (uint64_t) layer) {
                    *(volatile uint64_t *) owner = 0;
                    const int pf_base = ly.pf_base;
                    if (pf_base >= n_slots) {
                        s_pf_stamp = stamp;
                        s_pf_k = pf->budget > 0 ? min(pf->budget, pf->k_pf) : pf->k_pf;
                        s_pf_base = pf_base + ly.set * s_pf_k;
                        s_pf_tags = (uint64_t *) (uintptr_t) tags_u + ly.tail * GGML_MOE_OG_PF_MAX_K;
                        // Hot and cold lookups can consume the pair in reverse submit order.
                        if (claim > og_ld_volatile_u64((const unsigned long long *) &pf->entered_layer)) {
                            *(volatile uint64_t *) &pf->entered_layer = claim;
                            __threadfence_system();
                        }
                    }
                }
                if (skip_jmode == GGML_MOE_OG_SKIP_MODE_LEADER && partner_ids != nullptr && partner_map_row != nullptr) {
                    const int p_layer = ggml_moe_og_skip_partner_layer(skip_joint_word);
                    if (p_layer >= 0 && p_layer < GGML_MOE_OG_PF_MAX_LAYERS) {
                        const ggml_moe_og_pf_layer & ply = pf->layers[p_layer];
                        const uint64_t * p_owner = (const uint64_t *) (uintptr_t) stamp_u + ply.tail;
                        const uint64_t p_claim = og_ld_volatile_u64((const unsigned long long *) p_owner);
                        const uint32_t p_stamp = (uint32_t) (p_claim >> 16);
                        if (p_stamp != 0 && (p_claim & 0xffff) == (uint64_t) p_layer && ply.pf_base >= partner_n_slots) {
                            // Peek only: follower claims and records prefetch stats for the partner bucket.
                            s_ppf_stamp = p_stamp;
                            s_ppf_k = pf->budget > 0 ? min(pf->budget, pf->k_pf) : pf->k_pf;
                            s_ppf_tags = (uint64_t *) (uintptr_t) tags_u + ply.tail * GGML_MOE_OG_PF_MAX_K;
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    const int e = t < n_ids ? ids[t] : -1;
    const bool valid = e >= 0 && e < n_expert;
    int slot0 = valid ? og_ld_volatile_i32(map_row + e) : -1;
    // Masked/sentinel routes (e < 0, e >= n_expert, or padded map_row[e] < 0 for smaller buckets) stay -1 and never miss.
    bool active = valid && slot0 >= 0;
    bool pf_hit = false;
    if (active && slot0 >= n_slots && s_pf_stamp != 0 && s_pf_tags != nullptr && s_pf_k > 0) {
        const uint64_t want = og_pf_pack_tag(s_pf_stamp, layer, e);
        for (int j = 0; j < s_pf_k; ++j) {
            if (atomicCAS((unsigned long long *) (s_pf_tags + j), 0ULL, 0ULL) == want) {
                slot0 = s_pf_base + j;
                pf_hit = true;
                atomicAdd(&s_pf_hits, 1u);
                atomicOr(&s_pf_used, 1u << j);
                break;
            }
        }
    }
    if (skip_jmode == GGML_MOE_OG_SKIP_MODE_FOLLOWER) {
        if (t < n_ids) {
            const bool fdrop = (t < 64) ? (((s_fdrop_lo >> t) & 1ULL) != 0ULL) : (((s_fdrop_hi >> (t - 64)) & 1ULL) != 0ULL);
            if (fdrop) {
                active = false;
                slot0  = -1;
            }
        }
    } else if (skip_w != nullptr) {
        const bool is_joint = (skip_jmode == GGML_MOE_OG_SKIP_MODE_LEADER && partner_ids != nullptr && partner_map_row != nullptr);
        const bool self_cold = active && !pf_hit && slot0 >= n_slots;
        int p_e = -1;
        bool p_active = false;
        bool p_cold = false;
        if (is_joint && t < n_ids && !active) {
            p_e = partner_ids[t];
            if (p_e >= 0 && p_e < n_expert) {
                const int pslot = og_ld_volatile_i32(partner_map_row + p_e);
                if (pslot >= 0) {
                    p_active = true;
                    if (pslot >= partner_n_slots) {
                        bool p_pf_hit = false;
                        if (s_ppf_stamp != 0 && s_ppf_tags != nullptr && s_ppf_k > 0) {
                            const int p_layer = ggml_moe_og_skip_partner_layer(skip_joint_word);
                            const uint64_t want = og_pf_pack_tag(s_ppf_stamp, p_layer, p_e);
                            for (int j = 0; j < s_ppf_k; ++j) {
                                if (og_ld_volatile_u64((const unsigned long long *) (s_ppf_tags + j)) == want) {
                                    p_pf_hit = true;
                                    break;
                                }
                            }
                        }
                        p_cold = !p_pf_hit;
                    }
                }
            }
        }
        // Fast exit: skip shared-memory staging, sorting, and rescue when there are zero cold misses.
        if (__syncthreads_or(self_cold || p_cold)) {
            __shared__ int32_t s_key[GGML_MOE_OG_RECORD_IDS];
            __shared__ float   s_w[GGML_MOE_OG_RECORD_IDS];
            __shared__ float   s_bytes[GGML_MOE_OG_RECORD_IDS];
            __shared__ uint8_t s_cold[GGML_MOE_OG_RECORD_IDS];
            __shared__ uint8_t s_drop[GGML_MOE_OG_RECORD_IDS];
            if (t < n_ids) {
                if (active) {
                    s_key[t]   = e;
                    s_bytes[t] = self_bytes > 0.0f ? self_bytes : 1.0f;
                    s_cold[t]  = self_cold ? 1 : 0;
                } else if (p_active) {
                    s_key[t]   = (1 << 24) | p_e;
                    s_bytes[t] = partner_bytes > 0.0f ? partner_bytes : 1.0f;
                    s_cold[t]  = p_cold ? 1 : 0;
                } else {
                    s_key[t]   = -1;
                    s_bytes[t] = 1.0f;
                    s_cold[t]  = 0;
                }
                s_w[t]    = skip_w[t];
                s_drop[t] = 0;
            }
            __syncthreads();
            if (t == 0) {
                const int n_tok = n_ids / n_used;
                const int floor_c = min(max(skip_rank_floor, 1), n_used);
                unsigned long long n_dropped = 0;
                for (int tok = 0; tok < n_tok; ++tok) {
                    const int base = tok * n_used;
                    bool tok_has_cold = false;
                    float total = 0.0f;
                    int order[GGML_MOE_OG_RECORD_IDS];
                    for (int j = 0; j < n_used; ++j) {
                        order[j] = j;
                        const float wj = s_w[base + j];
                        if (wj > 0.0f) { total += wj; }
                        if (s_cold[base + j]) { tok_has_cold = true; }
                    }
                    if (!tok_has_cold || total <= 0.0f) { continue; }
                    // Protect top skip_rank_floor routes by router weight descending (ties keep original rank).
                    for (int a = 1; a < n_used; ++a) {
                        const int v = order[a];
                        const float wv = s_w[base + v];
                        int b = a - 1;
                        while (b >= 0 && (s_w[base + order[b]] < wv || (s_w[base + order[b]] == wv && order[b] > v))) {
                            order[b + 1] = order[b];
                            --b;
                        }
                        order[b + 1] = v;
                    }
                    // Collect droppable cold routes below floor_c and rank by w_i / bytes_i ascending
                    // so heavier misses (e.g. mxfp4 hot) are skipped before lighter misses of equal weight.
                    int cand[GGML_MOE_OG_RECORD_IDS];
                    float cand_score[GGML_MOE_OG_RECORD_IDS];
                    int n_cand = 0;
                    for (int r = n_used - 1; r >= floor_c; --r) {
                        const int idx = base + order[r];
                        if (!s_cold[idx]) { continue; }
                        const float wi = s_w[idx] > 0.0f ? s_w[idx] : 0.0f;
                        const float sc = wi / s_bytes[idx];
                        int pos = n_cand;
                        while (pos > 0) {
                            const int prev = cand[pos - 1];
                            const float prev_w = s_w[prev] > 0.0f ? s_w[prev] : 0.0f;
                            const bool swap = is_joint
                                ? (cand_score[pos - 1] > sc || (cand_score[pos - 1] == sc && prev_w > wi))
                                : (prev_w > wi);
                            if (!swap) { break; }
                            cand[pos] = cand[pos - 1];
                            cand_score[pos] = cand_score[pos - 1];
                            --pos;
                        }
                        cand[pos] = idx;
                        cand_score[pos] = sc;
                        ++n_cand;
                    }
                    const float max_drop = skip_budget * total + 1e-6f * total;
                    float dropped_mass = 0.0f;
                    for (int c = 0; c < n_cand; ++c) {
                        const int idx = cand[c];
                        const float wi = s_w[idx] > 0.0f ? s_w[idx] : 0.0f;
                        if (dropped_mass + wi <= max_drop) {
                            s_drop[idx] = 1;
                            dropped_mass += wi;
                            ++n_dropped;
                        }
                    }
                }
                if (n_tok > 1 && n_dropped > 0) { // as the host rule: an expert another token of the batch keeps is not dropped
                    for (int i = 0; i < n_ids && n_dropped > 0; ++i) {
                        if (!s_drop[i]) { continue; }
                        const int32_t ki = s_key[i];
                        for (int j = 0; j < n_ids; ++j) {
                            if (s_key[j] >= 0 && !s_drop[j] && s_key[j] == ki) {
                                s_drop[i] = 0;
                                --n_dropped;
                                break;
                            }
                        }
                    }
                }
                s_n_dropped = n_dropped;
                if (is_joint && n_dropped > 0) {
                    uint64_t m0 = 0ULL;
                    uint64_t m1 = 0ULL;
                    for (int i = 0; i < n_ids; ++i) {
                        if (s_drop[i]) {
                            if (i < 64) { m0 |= (1ULL << i); }
                            else        { m1 |= (1ULL << (i - 64)); }
                        }
                    }
                    s_drop_m0 = m0;
                    s_drop_m1 = m1;
                }
            }
            __syncthreads();
            if (t < n_ids && s_drop[t] && active) {
                active = false;
                slot0  = -1;
            }
        }
    }
    if (s_pf_enabled && active && !pf_hit && slot0 >= n_slots) {
        atomicAdd(&s_pf_misses, 1u);
    }
    const int n_miss_routes = __syncthreads_count(active && !pf_hit && slot0 >= n_slots);
    const int miss = n_miss_routes > 0;

    if (t == 0) {
        if (s_n_dropped > 0) {
            *(volatile unsigned long long *) &ring->n_skip_dropped += s_n_dropped;
        }
        if (s_pf_hits || s_pf_misses) {
            ggml_moe_og_pf_ring * pf = (ggml_moe_og_pf_ring *) (uintptr_t) ring->pf_ring_ptr;
            if (pf) {
                pf->stat_hits += s_pf_hits;
                pf->stat_used_copies += __popc(s_pf_used);
                pf->stat_demand_misses += s_pf_misses;
            }
        }
        const unsigned long long seq = ctrl[0] + 1;   // one block: no other writer of the counter
        ctrl[0] = seq;
        ctrl[1] = seq;
        if (skip_jmode == GGML_MOE_OG_SKIP_MODE_LEADER) {
            ctrl[6] = s_drop_m0;
            ctrl[7] = (s_drop_m1 & 0xFFFFULL) | ((seq & 0xFFFFFFFFFFFFULL) << 16);
        }
        s_seq = seq;
        ggml_moe_og_rec * rec = &ring->rec[seq % GGML_MOE_OG_RING];
        *(volatile unsigned long long *) &rec->seq = 0;   // seqlock: a reader that sees 0 or a new value retries
        __threadfence_system();
        rec->layer   = layer;
        rec->n_ids   = n_ids;
        rec->n_used  = n_used;
        rec->need    = miss ? 1 : 0;
        rec->row     = row;
        rec->n_slots = n_slots;
        if (ring->exact_ext_ptr != 0ULL) {
            ggml_moe_og_exact_ext * ext = (ggml_moe_og_exact_ext *) (uintptr_t) ring->exact_ext_ptr;
            const unsigned long long rslot = seq % GGML_MOE_OG_RING;
            ext->rec[rslot].flags         = 0;
            ext->rec[rslot].n_guaranteed  = 0;
            ext->rec[rslot].n_skip_prefix = 0;
        }
    }
    __syncthreads();
    const unsigned long long seq = s_seq;
    if (t < n_ids) {
        ring->rec[seq % GGML_MOE_OG_RING].ids[t] = (active && !pf_hit) ? e : -1;
    }
    // ONEGRAPH CPU-split: zero PCIe reads on all-hit layers! Only touch cs_ring on misses when x_latent is attached.
    if (d_layer_seq != nullptr && layer >= 0 && layer < GGML_MOE_OG_PF_MAX_LAYERS) {
        if (!miss || x_latent == nullptr || x_n_embd <= 0 || x_n_embd > GGML_MOE_OG_CS_MAX_EMBD) {
            if (t == 0) { d_layer_seq[layer] = 0ULL; }
        } else {
            ggml_moe_og_cs_ring * cs_ring = (ggml_moe_og_cs_ring *) (uintptr_t) ring->cs_ring_ptr;
            const int n_tok = (n_used > 0 && (n_ids % n_used) == 0) ? (n_ids / n_used) : 0;
            const int min_m = (cs_ring != nullptr && cs_ring->enabled != 0)
                ? (cs_ring->min_misses > 0 ? cs_ring->min_misses : 1) : 0x7fffffff;
            if (cs_ring != nullptr && cs_ring->enabled != 0 && n_miss_routes >= min_m &&
                    n_tok > 0 && n_tok <= GGML_MOE_OG_CS_MAX_TOKENS) {
                ggml_moe_og_cs_slot * cs_slot = &cs_ring->slot[seq % GGML_MOE_OG_CS_RING];
                const int total_f = n_tok * x_n_embd;
                if ((total_f & 3) == 0 && (((uintptr_t) x_latent | (uintptr_t) cs_slot->x) & 15) == 0) {
                    const float4 * s4 = (const float4 *) x_latent;
                    float4       * d4 = (float4 *) cs_slot->x;
                    for (int i = t; i < total_f / 4; i += blockDim.x) { d4[i] = s4[i]; }
                } else {
                    for (int i = t; i < total_f; i += blockDim.x) { cs_slot->x[i] = x_latent[i]; }
                }
                if (t == 0) {
                    cs_slot->n_tokens = n_tok;
                    cs_slot->n_embd   = x_n_embd;
                    cs_slot->n_route  = 0;
                    cs_slot->seq      = seq;
                    d_layer_seq[layer] = seq;
                }
            } else if (t == 0) {
                d_layer_seq[layer] = 0ULL;
                if (cs_ring != nullptr) {
                    cs_ring->slot[seq % GGML_MOE_OG_CS_RING].seq = 0ULL;
                }
            }
        }
    }
    __threadfence_system();
    __syncthreads();
    if (t == 0) {
        ggml_moe_og_rec * rec = &ring->rec[seq % GGML_MOE_OG_RING];
        *(volatile unsigned long long *) &rec->seq = seq;
        *(volatile unsigned long long *) &ring->last = seq;
        __threadfence_system();
        unsigned long long state = 0;
        if (miss) {
            state = 1;
            const unsigned long long t0 = og_now_ns();
            while (og_ld_volatile_u64((const unsigned long long *) &rec->done) != seq) {
#if __CUDA_ARCH__ >= 700
                __nanosleep(256);
#endif
                if (og_now_ns() - t0 > timeout_ns) {
                    if (*(volatile unsigned long long *) &ring->error == 0) {
                        *(volatile unsigned long long *) &ring->error = seq;
                    }
                    __threadfence_system();
                    state = 2;
                    break;
                }
            }
            __threadfence_system();
        }
        if (state != 1 && d_layer_seq != nullptr && layer >= 0 && layer < GGML_MOE_OG_PF_MAX_LAYERS) {
            d_layer_seq[layer] = 0ULL;
        }
        ctrl[2] = state;
    }
    if (t < n_ids) {
        if (!miss) {
            out[t] = active ? slot0 : -1;
        } else {
            out[t] = pf_hit ? slot0 : (active ? -1 : -2);
        }
    }
}

// Async prefetch tag writer (runs on pf_stream right after cudaMemcpyAsync for one expert)
static __global__ void k_moe_og_pf_tag(uint64_t * dst, uint64_t val) {
    __threadfence();
    atomicExch((unsigned long long *) dst, (unsigned long long) val);
    __threadfence();
}

// Signals exact demand copy completion on ctx.stream() so idle-window prefetch opens only after exact misses finish.
static __global__ void k_moe_og_pf_idle_open(const unsigned long long * ctrl, ggml_moe_og_ring * ring) {
    if (threadIdx.x != 0 || blockIdx.x != 0) {
        return;
    }
    ggml_moe_og_pf_ring * pf = (ggml_moe_og_pf_ring *) (uintptr_t) ring->pf_ring_ptr;
    if (pf && og_ld_volatile_u64((const unsigned long long *) &pf->idle_mode) != 0) {
        __threadfence_system();
        *(volatile uint64_t *) &pf->demand_done_seq = ctrl[1];
        __threadfence_system();
    }
}

// Non-blocking GPU prefetch submitter (runs after layer L FFN to prefetch cold predicted experts for layer L+1)
static __global__ void k_moe_og_pf_submit(const int32_t * __restrict__ pred_ids, int n_pred, const int32_t * map_row,
        int n_expert, int n_slots, unsigned long long * ctrl, ggml_moe_og_ring * ring, int tgt_layer, int k_pf) {
    __shared__ int s_cand[GGML_MOE_OG_PF_MAX_K];
    const int t = threadIdx.x;
    const int lim = min(n_pred, min(k_pf, GGML_MOE_OG_PF_MAX_K));
    int cold_e = -1;
    if (t < lim) {
        const int e = pred_ids[t];
        if (e >= 0 && e < n_expert && og_ld_volatile_i32(map_row + e) >= n_slots) {
            cold_e = e;
        }
        s_cand[t] = cold_e;
    }
    __syncthreads();
    if (t != 0) {
        return;
    }
    ggml_moe_og_pf_ring * pf = (ggml_moe_og_pf_ring *) (uintptr_t) ring->pf_ring_ptr;
    const uint64_t stamp_u = pf ? og_ld_volatile_u64((const unsigned long long *) &pf->d_stamp_ptr) : 0;
    if (!pf || !stamp_u || tgt_layer < 0 || tgt_layer >= GGML_MOE_OG_PF_MAX_LAYERS) {
        return;
    }
    if (og_ld_volatile_u64((const unsigned long long *) &pf->enabled) == 0) {
        return;
    }
    const uint32_t stamp = og_pf_claim(ctrl, stamp_u, pf->layers[tgt_layer].tail, tgt_layer);
    if (!stamp) {
        return;
    }
    int n_cold = 0;
    int uniq[GGML_MOE_OG_PF_MAX_K];
    for (int i = 0; i < lim; ++i) {
        const int e = s_cand[i];
        if (e < 0) {
            continue;
        }
        bool dup = false;
        for (int j = 0; j < n_cold; ++j) {
            if (uniq[j] == e) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            uniq[n_cold++] = e;
        }
    }
    if (n_cold == 0) {
        return;
    }
    const unsigned long long seq = ctrl[3] + 1ULL;
    ctrl[3] = seq;
    ggml_moe_og_pf_rec * rec = &pf->rec[seq % GGML_MOE_OG_PF_RING];
    *(volatile unsigned long long *) &rec->seq = 0;
    __threadfence_system();
    rec->stamp  = (uint64_t) stamp;
    rec->layer  = tgt_layer;
    rec->n_cold = n_cold;
    for (int i = 0; i < n_cold; ++i) {
        rec->experts[i] = uniq[i];
    }
    __threadfence_system();
    *(volatile unsigned long long *) &rec->seq = seq;
    *(volatile unsigned long long *) &pf->last = seq;
    __threadfence_system();
}

// Non-blocking GPU prefetch submitter reading raw F32 router scores [n_scores, n_tokens] directly
// (eliminates transpose + cont + pool_2d + argsort_top_k + cont graph ops; exact up to 512 experts).
// remap_row == nullptr: router ids are the map's expert ids (n_scores == n_expert).
// remap_row != nullptr (PFPRIOR, split hot/cold banks): remap_row[router id] = this bank's local expert id or -1 (the
// expert is in the other bank); the top-k is taken over all router scores, then only this bank's experts are kept.
static __global__ void k_moe_og_pf_submit_f32(const float * __restrict__ scores, int n_scores, int n_tokens, const int32_t * map_row,
        const int32_t * __restrict__ remap_row, int n_expert, int n_slots, unsigned long long * ctrl, ggml_moe_og_ring * ring,
        int tgt_layer, int k_pf) {
    __shared__ float   s_val[512];
    __shared__ int16_t s_cold[512]; // local expert id of a non-resident expert of this bank, else -1
    const int t = threadIdx.x;
    const int n_scan = min(n_scores, 512);
    for (int e = t; e < n_scan; e += blockDim.x) {
        float v = scores[e];
        for (int r = 1; r < n_tokens; ++r) {
            const float vr = scores[r * n_scores + e];
            if (vr > v) { v = vr; }
        }
        s_val[e]  = v;
        const int loc = remap_row ? remap_row[e] : e;
        s_cold[e] = (loc >= 0 && loc < n_expert && og_ld_volatile_i32(map_row + loc) >= n_slots) ? (int16_t) loc : (int16_t) -1;
    }
    __syncthreads();

    if (t != 0) {
        return;
    }
    ggml_moe_og_pf_ring * pf = (ggml_moe_og_pf_ring *) (uintptr_t) ring->pf_ring_ptr;
    const uint64_t stamp_u = pf ? og_ld_volatile_u64((const unsigned long long *) &pf->d_stamp_ptr) : 0;
    if (!pf || !stamp_u || tgt_layer < 0 || tgt_layer >= GGML_MOE_OG_PF_MAX_LAYERS) {
        return;
    }
    if (og_ld_volatile_u64((const unsigned long long *) &pf->enabled) == 0) {
        return;
    }
    const uint32_t stamp = og_pf_claim(ctrl, stamp_u, pf->layers[tgt_layer].tail, tgt_layer);
    if (!stamp) {
        return;
    }
    const int k_top = min(k_pf, GGML_MOE_OG_PF_MAX_K);
    const int lim   = min(pf->budget > 0 ? min(pf->budget, k_top) : k_top, GGML_MOE_OG_PF_MAX_K);
    int n_cold = 0;
    int uniq[GGML_MOE_OG_PF_MAX_K];
    for (int pick = 0; pick < k_top && n_cold < lim; ++pick) {
        float mv = -1e29f;
        int   mi = -1;
        for (int i = 0; i < n_scan; ++i) {
            if (s_val[i] > mv) {
                mv = s_val[i];
                mi = i;
            }
        }
        if (mi < 0) {
            break;
        }
        if (s_cold[mi] >= 0) {
            uniq[n_cold++] = s_cold[mi];
        }
        s_val[mi] = -1e30f;
    }
    if (n_cold == 0) {
        return;
    }
    if (remap_row) {
        pf->stat_remapped++;
    }
    const unsigned long long seq = ctrl[3] + 1ULL;
    ctrl[3] = seq;
    ggml_moe_og_pf_rec * rec = &pf->rec[seq % GGML_MOE_OG_PF_RING];
    *(volatile unsigned long long *) &rec->seq = 0;
    __threadfence_system();
    rec->stamp  = (uint64_t) stamp;
    rec->layer  = tgt_layer;
    rec->n_cold = n_cold;
    for (int i = 0; i < n_cold; ++i) {
        rec->experts[i] = uniq[i];
    }
    __threadfence_system();
    *(volatile unsigned long long *) &rec->seq = seq;
    *(volatile unsigned long long *) &pf->last = seq;
    __threadfence_system();
}

// kernel 2: the answer's copies (all blocks), then the map changes and the slots (block 0). The answer is read once
// per block into shared memory (each read of host memory is a PCIe round trip).
template<bool batched>
static __global__ void k_moe_og_apply(const int32_t * __restrict__ ids, int n_ids, int32_t * map, int row, int n_expert,
        int n_slots, const unsigned long long * ctrl, const ggml_moe_og_ring * ring, int32_t * __restrict__ out,
        const ggml_cuda_msd_cm_table * cm_tab) {
    __shared__ unsigned long long s_copy[GGML_MOE_OG_MAX_COPY*3];
    __shared__ int s_upd[GGML_MOE_OG_MAX_UPD*2];
    __shared__ int s_n[2];
    const unsigned long long state = ctrl[2];
    if (state == 0) {
        return;   // all hits: kernel 1 wrote the slots
    }
    const unsigned long long seq = ctrl[1];
    const ggml_moe_og_rec * rec = &ring->rec[seq % GGML_MOE_OG_RING]; // answered before kernel 1 ended: plain loads
    const int t = threadIdx.x;
    if (t == 0) {
        s_n[0] = state == 1 ? max(0, min(rec->n_copy, GGML_MOE_OG_MAX_COPY)) : 0;
        s_n[1] = state == 1 ? max(0, min(rec->n_upd,  GGML_MOE_OG_MAX_UPD))  : 0;
    }
    __syncthreads();
    const int n_copy = s_n[0], n_upd = s_n[1];
    const unsigned long long * c64 = (const unsigned long long *) rec->copy;
    const int stripes = batched ? max(1, min(n_copy, (int) gridDim.x)) : 1;
    const int stripe = blockIdx.x % stripes;
    if (batched) {
        const int c = stripe + t / 3 * stripes;
        if (c < n_copy) {
            s_copy[3*c + t%3] = c64[3*c + t%3];
        }
    } else {
        for (int i = t; i < n_copy*3; i += blockDim.x) {
            s_copy[i] = c64[i];
        }
    }
    if (blockIdx.x == 0) {
        const int * u32 = (const int *) rec->upd;
        for (int i = t; i < n_upd*2; i += blockDim.x) {
            s_upd[i] = u32[i];
        }
    }
    __syncthreads();

    // each copy is split over the blocks, 16 bytes per thread and step when aligned
    // Stripe the grid over descriptors. Each stripe covers one whole range before taking another.
    const size_t step = (size_t) ((gridDim.x - 1 - stripe) / stripes + 1) * blockDim.x;
    const size_t i0   = (size_t) (blockIdx.x / stripes) * blockDim.x + t;
    for (int c = stripe; c < n_copy; c += stripes) {
        const char * src = (const char *) (uintptr_t) s_copy[3*c + 0];
        char       * dst = (char *) (uintptr_t) s_copy[3*c + 1];
        const size_t bytes = (size_t) s_copy[3*c + 2];
        if (ggml_cuda_msd_cm_copy(cm_tab, (const uint8_t *) src, (uint8_t *) dst, bytes, blockIdx.x / stripes, (gridDim.x - 1 - stripe) / stripes + 1)) {
            continue;
        }
        if ((((uintptr_t) src | (uintptr_t) dst | bytes) & 15) == 0) {
            const int4 * __restrict__ s4 = (const int4 *) src;
            int4       * __restrict__ d4 = (int4 *) dst;
            const size_t n16 = bytes >> 4;
            size_t i = i0;
            for (; n16 > 3 * step && i < n16 - 3 * step; i += 4 * step) {
                const int4 v0 = s4[i];
                const int4 v1 = s4[i + step];
                const int4 v2 = s4[i + 2 * step];
                const int4 v3 = s4[i + 3 * step];
                d4[i]            = v0;
                d4[i + step]     = v1;
                d4[i + 2 * step] = v2;
                d4[i + 3 * step] = v3;
            }
            for (; n16 > step && i < n16 - step; i += 2 * step) {
                const int4 v0 = s4[i];
                const int4 v1 = s4[i + step];
                d4[i]        = v0;
                d4[i + step] = v1;
            }
            for (; i < n16; i += step) {
                d4[i] = s4[i];
            }
        } else {
            for (size_t i = i0; i < bytes; i += step) {
                dst[i] = src[i];
            }
        }
    }
    if (blockIdx.x != 0) {
        return;
    }
    const ggml_moe_og_cs_slot * cs_slot = nullptr;
    bool cs_active = false;
    if (state == 1) {
        const ggml_moe_og_cs_ring * cs_ring = (const ggml_moe_og_cs_ring *) (uintptr_t) ring->cs_ring_ptr;
        if (cs_ring != nullptr && cs_ring->enabled != 0) {
            cs_slot = &cs_ring->slot[seq % GGML_MOE_OG_CS_RING];
            cs_active =
                og_ld_volatile_u64((const unsigned long long *) &cs_slot->seq) == seq &&
                og_ld_volatile_i32((const int *) &cs_slot->n_route) > 0;
        }
    }
    int slot = -1;
    if (t < n_ids) {
        const int prev_out = out[t];
        if (cs_active && (*(const volatile int8_t *) &cs_slot->route_to_cpu[t]) >= 0) {
            slot = -1; // route computed on host CPU pool: GPU MUL_MAT_ID skips it with exact 0 output
        } else if (prev_out >= n_slots) {
            slot = prev_out; // already resolved to a valid prefetch slot by k_moe_og_publish
        } else if (prev_out == -2) {
            slot = -1; // masked or skipped route (dropped by OG skip or originally invalid)
        } else {
            const int e = ids[t];
            if (e >= 0 && e < n_expert) {
                const int key = row*n_expert + e;
                slot = map[key];
                for (int u = 0; u < n_upd; ++u) {
                    if (s_upd[2*u] == key) {
                        slot = s_upd[2*u + 1];
                    }
                }
                if (slot >= n_slots) {
                    slot = 0; // only after a timeout (the host aborts on ring->error); never an out-of-range slot
                }
            } else {
                slot = -1; // masked/skipped bucket route (e < 0 or sentinel e >= n_expert): preserve -1
            }
        }
    }
    __syncthreads();
    for (int u = t; u < n_upd; u += blockDim.x) {
        map[s_upd[2*u]] = s_upd[2*u + 1];   // distinct keys: the worker writes one change per entry
    }
    if (t < n_ids) {
        out[t] = slot;
    }
}

// ONEGRAPH CPU-split join kernel: splices host-computed outputs for CPU routes into dst [K1, R, T].
// Reads d_layer_seq[layer] directly from GPU VRAM (zero PCIe traffic on all-hit / below-min_misses layers!).
static __global__ void k_moe_og_cpu_join(
        const float * src,
        float       * dst,
        int K1, int n_routes, int layer,
        const uint64_t * __restrict__ d_layer_seq,
        ggml_moe_og_ring * ring,
        unsigned long long timeout_ns) {
    const int q = (int) blockIdx.x;
    if (q >= n_routes) {
        return;
    }
    const uint64_t seq = (d_layer_seq != nullptr && layer >= 0 && layer < GGML_MOE_OG_PF_MAX_LAYERS)
        ? d_layer_seq[layer] : 0ULL;
    if (seq == 0ULL && src == dst) {
        return; // fast-exit: all-hit or below min_misses, zero PCIe reads, in-place buffer already holds exact GPU outputs
    }
    const int t = (int) threadIdx.x;
    __shared__ int s_cpu_b;
    __shared__ const float * s_cpu_ptr;
    if (t == 0) {
        s_cpu_b   = -1;
        s_cpu_ptr = nullptr;
        if (seq != 0ULL) {
            ggml_moe_og_cs_ring * cs_ring = (ggml_moe_og_cs_ring *) (uintptr_t) ring->cs_ring_ptr;
            if (cs_ring != nullptr && cs_ring->enabled != 0) {
                ggml_moe_og_cs_slot * cs_slot = &cs_ring->slot[seq % GGML_MOE_OG_CS_RING];
                const bool cs_ready =
                    og_ld_volatile_u64((const unsigned long long *) &cs_slot->seq) == seq &&
                    og_ld_volatile_i32((const int *) &cs_slot->n_route) > 0;
                const int b = cs_ready ? (int) (*(const volatile int8_t *) &cs_slot->route_to_cpu[q]) : -1;
                if (b >= 0 && b < GGML_MOE_OG_CS_MAX_ROUTES) {
                    const unsigned long long t0 = og_now_ns();
                    bool timed_out = false;
                    while (og_ld_volatile_u64((const unsigned long long *) &cs_slot->done) < seq) {
#if __CUDA_ARCH__ >= 700
                        __nanosleep(256);
#endif
                        if (og_now_ns() - t0 > timeout_ns) {
                            timed_out = true;
                            if (b == 0) {
                                atomicAdd((unsigned long long *) &cs_ring->gpu_timeouts, 1ULL);
                            }
                            if (*(volatile unsigned long long *) &ring->error == 0) {
                                *(volatile unsigned long long *) &ring->error = seq;
                            }
                            __threadfence_system();
                            if (cs_ring->timeout_abort) {
                                __trap();
                            }
                            break;
                        }
                    }
                    if (timed_out) {
                        s_cpu_b   = -2;
                        s_cpu_ptr = nullptr;
                    } else {
                        if (b == 0) {
                            atomicAdd((unsigned long long *) &cs_ring->gpu_wait_ns, og_now_ns() - t0);
                            atomicAdd((unsigned long long *) &cs_ring->gpu_joins, 1ULL);
                        }
                        __threadfence_system();
                        s_cpu_b   = b;
                        s_cpu_ptr = cs_slot->out + (size_t) b * (size_t) K1;
                    }
                }
            }
        }
    }
    __syncthreads();

    float * d_row = dst + (size_t) q * (size_t) K1;
    if (s_cpu_b >= 0) {
        const float * c_row = s_cpu_ptr;
        for (int c = t; c < K1; c += blockDim.x) {
            d_row[c] = __ldcv(c_row + c);
        }
    } else if (s_cpu_b == -2) {
        for (int c = t; c < K1; c += blockDim.x) {
            d_row[c] = 0.0f;
        }
    } else if (src != dst) {
        const float * s_row = src + (size_t) q * (size_t) K1;
        if ((K1 & 3) == 0 && (((uintptr_t) s_row | (uintptr_t) d_row) & 15) == 0) {
            const float4 * s4 = (const float4 *) s_row;
            float4       * d4 = (float4 *) d_row;
            for (int c = t; c < K1 / 4; c += blockDim.x) { d4[c] = s4[c]; }
        } else {
            for (int c = t; c < K1; c += blockDim.x) { d_row[c] = s_row[c]; }
        }
    }
}

// A scheduler split before the view, or a different first consumer, requires a synchronous lookup.
int ggml_cuda_moe_og_join(ggml_cgraph * graph, int i) {
    const auto * slots = ggml_graph_node(graph, i);
    for (int j = i + 1; j < ggml_graph_n_nodes(graph); ++j) {
        const auto * node = ggml_graph_node(graph, j);
        for (const auto * src : node->src) {
            if (src == slots) {
                return node->op == GGML_OP_RESHAPE && node->src[0] == slots && node->src[1] == slots->src[0] ? j : -1;
            }
        }
    }
    return -1;
}

static bool og_bank_shape_valid(const ggml_tensor * b, int32_t min_slots) {
    if (!b || min_slots <= 0 || ggml_nbytes(b) == 0 || b->ne[3] != 1) {
        return false;
    }
    if (b->ne[2] >= min_slots && b->nb[2] > 0 && (size_t) b->ne[2] * b->nb[2] <= ggml_nbytes(b)) {
        return true;
    }
    if (b->ne[2] == 1 && b->ne[1] >= min_slots && b->nb[1] > 0 && (size_t) b->ne[1] * b->nb[1] <= ggml_nbytes(b)) {
        return true;
    }
    return false;
}

bool ggml_cuda_moe_og_supported(const ggml_tensor * op) {
    if (!op || !ggml_is_contiguous(op)) {
        return false;
    }
    auto og_d_layer_seq_valid = [](const ggml_tensor * s) {
        return s != nullptr && s->type == GGML_TYPE_I64 && ggml_is_contiguous(s) &&
               ggml_nelements(s) >= GGML_MOE_OG_PF_MAX_LAYERS &&
               (s->data == nullptr || (((uintptr_t) s->data & 7u) == 0u));
    };
    const int32_t * p0 = (const int32_t *) op->op_params;
    if (p0[5] == GGML_MOE_OG_MODE_CPU_JOIN) {
        const ggml_tensor * src = op->src[0];
        const ggml_tensor * map = op->src[1];
        const ggml_tensor * ctrl = op->src[2];
        const ggml_tensor * lseq = op->src[3];
        int64_t ring_i = 0;
        memcpy(&ring_i, p0 + 6, sizeof(ring_i));
        return op->type == GGML_TYPE_F32 && src != nullptr && src->type == GGML_TYPE_F32 && ggml_is_contiguous(src) &&
               map != nullptr && ctrl != nullptr && ring_i != 0 &&
               p0[1] >= 0 && p0[1] < GGML_MOE_OG_PF_MAX_LAYERS &&
               (lseq == nullptr || og_d_layer_seq_valid(lseq)) &&
               op->ne[0] == src->ne[0] && op->ne[1] == src->ne[1] && op->ne[2] == src->ne[2] &&
               op->ne[3] == 1 && src->ne[3] == 1 &&
               op->ne[0] > 0 && op->ne[0] <= GGML_MOE_OG_CS_MAX_EMBD &&
               op->ne[1] > 0 && op->ne[2] > 0 &&
               op->ne[1] <= GGML_MOE_OG_CS_MAX_ROUTES && op->ne[2] <= GGML_MOE_OG_CS_MAX_ROUTES &&
               op->ne[1] * op->ne[2] <= GGML_MOE_OG_CS_MAX_ROUTES;
    }
    if (op->type != GGML_TYPE_I32) {
        return false;
    }
    const ggml_tensor * ids  = op->src[0];
    const ggml_tensor * map  = op->src[1];
    const ggml_tensor * ctrl = op->src[2];
    if (!ids || !map || !ctrl || !ggml_is_contiguous(ids) || !ggml_is_contiguous(ctrl)) {
        return false;
    }
    // Packed 2D I32 slot map [n_expert, n_rows]: kernels index map_base + row * n_expert directly.
    if (map->type != GGML_TYPE_I32 || !ggml_is_contiguous(map) ||
            map->ne[0] <= 0 || map->ne[1] <= 0 || map->ne[2] != 1 || map->ne[3] != 1 ||
            map->ne[0] > INT32_MAX || map->ne[1] > INT32_MAX || map->ne[0] * map->ne[1] > INT32_MAX ||
            map->nb[0] != sizeof(int32_t) || map->nb[1] != (size_t) map->ne[0] * sizeof(int32_t)) {
        return false;
    }
    // Control storage must be 8-byte aligned for uint64_t ctrl[] accesses once allocated.
    if (ctrl->data != nullptr && (((uintptr_t) ctrl->data & 7u) != 0u)) {
        return false;
    }
    const int32_t * p = (const int32_t *) op->op_params;
    const int32_t row     = p[0];
    const int32_t layer   = p[1];
    const int32_t n_slots = p[2];
    const int32_t n_used  = p[3];
    const int32_t op_mode = p[5];
    int64_t ring_i = 0;
    memcpy(&ring_i, p + 6, sizeof(ring_i));
    if (ring_i == 0 || row < 0 || row >= map->ne[1] || layer < 0 || n_slots <= 0 || n_used <= 0) {
        return false;
    }
    if (op_mode == GGML_MOE_OG_MODE_SLOTS || op_mode == GGML_MOE_OG_EARLY) {
        if (ggml_nbytes(ctrl) < GGML_MOE_OG_CTRL_BYTES || ids->type != GGML_TYPE_I32) {
            return false;
        }
        // fork: Nano verify and early demand records carry up to 8 rows x 10 routes
        const int64_t n_ids = ggml_nelements(ids);
        if (n_ids < 1 || n_ids > GGML_MOE_OG_RECORD_IDS || (n_ids % n_used) != 0 || ggml_nelements(op) != n_ids) {
            return false;
        }
        if (op->src[3] != nullptr) { // skip weights: F32, contiguous, one per id
            const ggml_tensor * w = op->src[3];
            float budget = 0.0f;
            memcpy(&budget, p + 10, sizeof(budget));
            if (w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || ggml_nelements(w) != n_ids ||
                    !std::isfinite(budget) || !(budget > 0.0f) || p[11] < 1) {
                return false;
            }
        }
        if (op->src[4] != nullptr) { // optional ONEGRAPH CPU-split latent input [K1, T]
            const ggml_tensor * xl = op->src[4];
            const int64_t n_tok = n_ids / n_used;
            if (xl->type != GGML_TYPE_F32 || !ggml_is_contiguous(xl) ||
                    n_tok <= 0 || n_tok > GGML_MOE_OG_CS_MAX_TOKENS ||
                    xl->ne[0] <= 0 || xl->ne[0] > GGML_MOE_OG_CS_MAX_EMBD ||
                    xl->ne[1] != n_tok || xl->ne[2] != 1 || xl->ne[3] != 1) {
                return false;
            }
        }
        if (op->src[5] != nullptr) {
            if (!og_d_layer_seq_valid(op->src[5]) || layer >= GGML_MOE_OG_PF_MAX_LAYERS) {
                return false;
            }
        }
        if (op->src[6] != nullptr) {
            const int jmode = ggml_moe_og_skip_joint_mode(p[12]);
            const ggml_tensor * jsrc = op->src[6];
            if (jsrc->type != GGML_TYPE_I32 || !ggml_is_contiguous(jsrc) || ggml_nelements(jsrc) != n_ids) {
                return false;
            }
            if (jmode == GGML_MOE_OG_SKIP_MODE_LEADER) {
                const int32_t p_row = ggml_moe_og_skip_partner_row(p[12]);
                float self_b = 0.0f, partner_b = 0.0f;
                memcpy(&self_b, p + 14, sizeof(self_b));
                memcpy(&partner_b, p + 15, sizeof(partner_b));
                if (op->src[3] == nullptr || p_row < 0 || p_row >= map->ne[1] || p[13] <= 0 ||
                        !std::isfinite(self_b) || !(self_b > 0.0f) ||
                        !std::isfinite(partner_b) || !(partner_b > 0.0f)) {
                    return false;
                }
            } else if (jmode == GGML_MOE_OG_SKIP_MODE_FOLLOWER) {
                if (op->src[3] != nullptr || ggml_moe_og_skip_partner_row(p[12]) >= GGML_MOE_OG_PF_MAX_LAYERS) {
                    return false;
                }
            } else {
                return false;
            }
        } else if (ggml_moe_og_skip_joint_mode(p[12]) != GGML_MOE_OG_SKIP_MODE_SINGLE) {
            return false;
        }
        return true;
    }
    if (op_mode == GGML_MOE_OG_MODE_PF_SUBMIT) {
        const ggml_tensor * remap = op->src[3];
        if (ggml_nbytes(ctrl) < GGML_MOE_OG_CTRL_BYTES) {
            return false;
        }
        if (ids->type == GGML_TYPE_F32) {
            if (map->ne[0] > INT16_MAX + 1 || map->ne[1] > GGML_MOE_OG_PF_MAX_LAYERS ||
                    layer >= map->ne[1] || n_used > GGML_MOE_OG_PF_MAX_K || ctrl->type != GGML_TYPE_I32) {
                return false;
            }
            if (remap != nullptr) {
                // PFPRIOR: router scores wider/narrower than the bank map, remapped per map row
                if (remap->type != GGML_TYPE_I32 || !ggml_is_contiguous(remap) || remap->ne[0] != ids->ne[0] || remap->ne[1] != map->ne[1] ||
                        remap->ne[2] != 1 || remap->ne[3] != 1) {
                    return false;
                }
            } else if (ids->ne[0] != map->ne[0]) {
                return false;
            }
            return ids->ne[0] >= 1 && ids->ne[0] <= 512 && ids->ne[1] >= 1 && ids->ne[1] <= 8 && ids->ne[2] == 1 && ids->ne[3] == 1;
        }
        if (remap != nullptr) {
            return false;
        }
        return ids->type == GGML_TYPE_I32 && ggml_nelements(ids) >= 1 && ggml_nelements(ids) <= GGML_MOE_OG_MAX_IDS;
    }
    if (op_mode == GGML_MOE_OG_MODE_EXACT_BEGIN || op_mode == GGML_MOE_OG_MODE_EXACT_WAIT ||
            op_mode == GGML_MOE_OG_MODE_EXACT_WAIT_UP || op_mode == GGML_MOE_OG_MODE_EXACT_WAIT_DOWN ||
            op_mode == GGML_MOE_OG_MODE_EXACT_VERIFY) {
        if (!ggml_moe_og_exact_layer_fits(map->ne[1], layer) || ggml_nbytes(ctrl) < GGML_MOE_OG_CTRL_BYTES_EXACT || ids->type != GGML_TYPE_I32) {
            return false;
        }
        const int64_t n_ids = ggml_nelements(ids);
        if (n_ids < 1 || n_ids > GGML_MOE_OG_MAX_IDS || (n_ids % n_used) != 0 || ggml_nelements(op) != n_ids) {
            return false;
        }
        if (op_mode == GGML_MOE_OG_MODE_EXACT_BEGIN || op_mode == GGML_MOE_OG_MODE_EXACT_VERIFY) {
            const bool dn_ok = og_bank_shape_valid(op->src[3], n_slots);
            const bool up_ok = og_bank_shape_valid(op->src[4], n_slots);
            const bool gt_ok = og_bank_shape_valid(op->src[5], n_slots);
            if ((op->src[3] && !dn_ok) || (op->src[4] && !up_ok) || (op->src[5] && !gt_ok)) {
                return false;
            }
            if (!dn_ok && !up_ok && !gt_ok) {
                return false;
            }
            if (op_mode == GGML_MOE_OG_MODE_EXACT_BEGIN) {
                const bool proj_pipe = (p[8] & GGML_MOE_OG_EXACT_FLAG_PROJ_PIPE) != 0;
                if (proj_pipe && (!dn_ok || (!up_ok && !gt_ok))) {
                    return false;
                }
            } else {
                const int64_t n_rows = n_ids / n_used;
                if (!ggml_moe_og_verify_shape_valid(n_rows, p[8], p[9])) {
                    return false;
                }
            }
        }
        return true;
    }
    return false;
}

static std::mutex og_pf_start_mutex;
static std::mutex og_pf_host_mutex;
static std::map<uintptr_t, ggml_moe_og_pf_ring *> og_pf_hosts;

static std::mutex og_v2_ring_mutex;
static std::map<uintptr_t, ggml_moe_og_ring *> og_v2_rings; // ring_dev -> validated v2 host ring

void ggml_backend_cuda_moe_og_pf_bind(void * ring_dev, void * pf_host) {
    if (ring_dev == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(og_pf_host_mutex);
    const uintptr_t key = (uintptr_t) ring_dev;
    if (pf_host == nullptr) {
        og_pf_hosts.erase(key);
    } else {
        og_pf_hosts[key] = (ggml_moe_og_pf_ring *) pf_host;
    }
}

void ggml_backend_cuda_moe_og_proto_info(uint32_t * version, size_t * rec_size, size_t * ring_size, size_t * ctrl_bytes) {
    if (version)    { *version    = GGML_MOE_OG_PROTO_VERSION; }
    if (rec_size)   { *rec_size   = sizeof(ggml_moe_og_rec); }
    if (ring_size)  { *ring_size  = sizeof(ggml_moe_og_ring); }
    if (ctrl_bytes) { *ctrl_bytes = GGML_MOE_OG_CTRL_BYTES; }
}

void ggml_backend_cuda_moe_og_proto_info_v2(uint32_t * version, size_t * rec_size, size_t * ring_size,
        size_t * ext_size, size_t * ctrl_bytes_legacy, size_t * ctrl_bytes_exact) {
    if (version)           { *version           = GGML_MOE_OG_PROTO_VERSION; }
    if (rec_size)          { *rec_size          = sizeof(ggml_moe_og_rec); }
    if (ring_size)         { *ring_size         = sizeof(ggml_moe_og_ring); }
    if (ext_size)          { *ext_size          = sizeof(ggml_moe_og_exact_ext); }
    if (ctrl_bytes_legacy) { *ctrl_bytes_legacy = GGML_MOE_OG_CTRL_BYTES; }
    if (ctrl_bytes_exact)  { *ctrl_bytes_exact  = GGML_MOE_OG_CTRL_BYTES_EXACT; }
}

static ggml_moe_og_ring * og_v2_ring_lookup(const ggml_moe_og_ring * ring_dev) {
    if (ring_dev == nullptr) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(og_v2_ring_mutex);
    const auto it = og_v2_rings.find((uintptr_t) ring_dev);
    return it != og_v2_rings.end() ? it->second : nullptr;
}

void * ggml_backend_cuda_moe_og_host_alias_v2(ggml_backend_t backend, void * ptr, size_t size,
        uint32_t proto_ver, size_t rec_size, size_t ring_size, size_t ext_size, size_t ctrl_bytes_exact) {
    if (!ggml_moe_og_proto_v2_compatible(proto_ver, rec_size, ring_size, ext_size, GGML_MOE_OG_CTRL_BYTES, ctrl_bytes_exact) ||
            size != sizeof(ggml_moe_og_ring)) {
        GGML_LOG_WARN("%s: [ONEGRAPH] rejected incompatible v2 protocol handshake "
                "(caller v%u rec=%zu ring=%zu ext=%zu ctrl=%zu size=%zu; backend v%u rec=%zu ring=%zu ext=%zu ctrl=%zu)\n",
                __func__,
                (unsigned) proto_ver, rec_size, ring_size, ext_size, ctrl_bytes_exact, size,
                (unsigned) GGML_MOE_OG_PROTO_VERSION, sizeof(ggml_moe_og_rec), sizeof(ggml_moe_og_ring),
                sizeof(ggml_moe_og_exact_ext), (size_t) GGML_MOE_OG_CTRL_BYTES_EXACT);
        return nullptr;
    }
    void * dev_ptr = ggml_backend_cuda_moe_og_host_alias(backend, ptr, size);
    if (dev_ptr == nullptr) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(og_v2_ring_mutex);
    og_v2_rings[(uintptr_t) dev_ptr] = (ggml_moe_og_ring *) ptr;
    return dev_ptr;
}

void ggml_backend_cuda_moe_og_v2_unbind(void * ring_dev) {
    if (ring_dev == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(og_v2_ring_mutex);
    og_v2_rings.erase((uintptr_t) ring_dev);
}

static ggml_moe_og_pf_ring * og_pf_lookup(const ggml_moe_og_ring * ring_dev) {
    if (ring_dev == nullptr) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(og_pf_host_mutex);
    const auto it = og_pf_hosts.find((uintptr_t) ring_dev);
    return it != og_pf_hosts.end() ? it->second : nullptr;
}

// One writer per counter. The lookup worker can sample them while copies are in flight.
static void og_pf_count(uint64_t * counter, uint64_t n = 1) {
    ggml_moe_og_store_rel(counter, ggml_moe_og_load_acq(counter) + n);
}

static void og_pf_worker_main(int dev, ggml_moe_og_pf_ring * pf) {
    ggml_cuda_set_device(dev);
    cudaStream_t pf_stream = nullptr;
    if (cudaStreamCreateWithFlags(&pf_stream, cudaStreamNonBlocking) != cudaSuccess) {
        (void) cudaGetLastError();
        ggml_moe_og_store_rel(&pf->enabled, 0);
        ggml_moe_og_store_rel(&pf->stopped, 1);
        return;
    }
    cudaEvent_t chunk_ev = nullptr;
    if (cudaEventCreateWithFlags(&chunk_ev, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        chunk_ev = nullptr;
    }
    uint64_t * d_tags  = (uint64_t *) (uintptr_t) ggml_moe_og_load_acq(&pf->d_tags_ptr);
    uint64_t * d_stamp = (uint64_t *) (uintptr_t) ggml_moe_og_load_acq(&pf->d_stamp_ptr);
    const size_t tags_bytes  = (size_t) GGML_MOE_OG_PF_MAX_LAYERS * GGML_MOE_OG_PF_MAX_K * sizeof(uint64_t);
    const size_t stamp_bytes = (size_t) GGML_MOE_OG_PF_MAX_LAYERS * sizeof(uint64_t);
    uint64_t next = 1;
    auto last_active = std::chrono::steady_clock::now();
    ggml_moe_og_pf_rec rec = {};
    while (!ggml_moe_og_load_acq(&pf->stop_req)) {
        if (ggml_moe_og_load_acq(&pf->pause_req)) {
            if (d_tags)  { (void) cudaMemsetAsync(d_tags,  0, tags_bytes,  pf_stream); }
            if (d_stamp) { (void) cudaMemsetAsync(d_stamp, 0, stamp_bytes, pf_stream); }
            (void) cudaStreamSynchronize(pf_stream);
            ggml_moe_og_store_rel(&pf->paused, 1);
            while (ggml_moe_og_load_acq(&pf->pause_req) && !ggml_moe_og_load_acq(&pf->stop_req)) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            next = ggml_moe_og_load_acq(&pf->last) + 1;
            last_active = std::chrono::steady_clock::now();
            ggml_moe_og_store_rel(&pf->paused, 0);
            continue;
        }
        const uint64_t s = ggml_moe_og_pf_poll(pf, next, &rec);
        if (s == 0) {
            const auto now = std::chrono::steady_clock::now();
            if (now - last_active < std::chrono::milliseconds(2)) {
                og_cpu_pause();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            continue;
        }
        next = s + 1;
        og_pf_count(&pf->stat_submitted);
        last_active = std::chrono::steady_clock::now();
        if (!d_tags || ggml_moe_og_load_acq(&pf->enabled) == 0 ||
                rec.layer < 0 || rec.layer >= pf->n_layers || rec.layer >= GGML_MOE_OG_PF_MAX_LAYERS) {
            continue;
        }
        const ggml_moe_og_pf_layer & ly = pf->layers[rec.layer];
        if (ly.n_tensors <= 0 || ly.k_pf <= 0 || ly.n_expert <= 0) {
            continue;
        }
        const int set = ly.set;
        const int slot_stride = pf->budget > 0 ? (std::min)(pf->budget, ly.k_pf) : ly.k_pf;
        int lim = (std::min)(rec.n_cold, slot_stride);
        const bool idle_mode = ggml_moe_og_load_acq(&pf->idle_mode) != 0;

        if (idle_mode) {
            const uint64_t arm_seq = ggml_moe_og_load_acq(&pf->demand_doorbell);
            const size_t chunk_sz_raw = (size_t) ggml_moe_og_load_acq(&pf->idle_chunk_bytes);
            const size_t chunk_sz = chunk_sz_raw >= 65536u ? chunk_sz_raw : 524288u;
            auto is_preempted = [&]() -> bool {
                if (ggml_moe_og_load_acq(&pf->pause_req) || ggml_moe_og_load_acq(&pf->stop_req) ||
                        ggml_moe_og_load_acq(&pf->enabled) == 0) {
                    return true;
                }
                if (ggml_moe_og_load_acq(&pf->demand_doorbell) != arm_seq) {
                    return true;
                }
                const uint64_t entered   = ggml_moe_og_load_acq(&pf->entered_layer);
                const uint64_t ent_stamp = entered >> 16;
                const int32_t  ent_layer = (int32_t) (entered & 0xffff);
                return ent_stamp > rec.stamp || (ent_stamp == rec.stamp && ent_layer == rec.layer);
            };
            // Wait until layer L's exact demand copies complete (demand_done_seq >= arm_seq) before starting any chunk.
            bool wait_aborted = false;
            while (ggml_moe_og_load_acq(&pf->demand_done_seq) < arm_seq) {
                if (is_preempted()) {
                    og_pf_count(&pf->stat_idle_preempted, (uint64_t) lim);
                    og_pf_count(&pf->stat_aborted_late,   (uint64_t) lim);
                    wait_aborted = true;
                    break;
                }
                og_cpu_pause();
            }
            if (wait_aborted) {
                continue;
            }
            bool halted = false;
            for (int j = 0; j < lim && !halted; ++j) {
                if (is_preempted()) {
                    og_pf_count(&pf->stat_idle_preempted, (uint64_t) (lim - j));
                    og_pf_count(&pf->stat_aborted_late,   (uint64_t) (lim - j));
                    break;
                }
                const int e = rec.experts[j];
                if (e < 0 || e >= ly.n_expert) {
                    continue;
                }
                const int slot = ly.pf_base + set * slot_stride + j;
                og_pf_count(&pf->stat_idle_issued);
                bool ok = true;
                uint64_t cbytes = 0;
                for (int ip = 0; ip < ly.n_tensors && ok; ++ip) {
                    char * dst_base = (char *) (uintptr_t) (ly.bank_base[ip] + (uint64_t) slot * ly.bank_stride[ip]);
                    const char * src_base = (const char *) (uintptr_t) (ly.host_base[ip] + (uint64_t) e * ly.host_stride[ip]);
                    const size_t nbytes = (size_t) ly.copy_bytes[ip];
                    // raw bytes from a host thread: never into a bank that may be held channel-major
                    if (!dst_base || !src_base || nbytes == 0 || ggml_cuda_moe_sparse_down_managed_overlap(dev, dst_base, nbytes)) {
                        ok = false;
                        break;
                    }
                    for (size_t off = 0; off < nbytes; off += chunk_sz) {
                        if (is_preempted()) {
                            uint64_t rem_chunks = (uint64_t) ((nbytes - off + chunk_sz - 1u) / chunk_sz);
                            for (int ip2 = ip + 1; ip2 < ly.n_tensors; ++ip2) {
                                rem_chunks += (uint64_t) (((size_t) ly.copy_bytes[ip2] + chunk_sz - 1u) / chunk_sz);
                            }
                            og_pf_count(&pf->stat_idle_preempted);
                            og_pf_count(&pf->stat_aborted_late, (uint64_t) (lim - j));
                            og_pf_count(&pf->stat_idle_aborted_chunks, rem_chunks);
                            ok = false;
                            halted = true;
                            break;
                        }
                        const size_t len = (std::min)(chunk_sz, nbytes - off);
                        if (cudaMemcpyAsync(dst_base + off, src_base + off, len, cudaMemcpyHostToDevice, pf_stream) != cudaSuccess) {
                            (void) cudaGetLastError();
                            og_pf_count(&pf->stat_errors);
                            ok = false;
                            break;
                        }
                        if (chunk_ev != nullptr && cudaEventRecord(chunk_ev, pf_stream) == cudaSuccess) {
                            while (cudaEventQuery(chunk_ev) == cudaErrorNotReady) {
                                if (ggml_moe_og_load_acq(&pf->pause_req) || ggml_moe_og_load_acq(&pf->stop_req)) {
                                    ok = false;
                                    halted = true;
                                    break;
                                }
                                og_cpu_pause();
                            }
                        } else {
                            (void) cudaStreamSynchronize(pf_stream);
                        }
                        og_pf_count(&pf->stat_idle_chunks);
                        cbytes += len;
                        if (!ok) {
                            break;
                        }
                    }
                }
                // Publish zero-copy takeover tag ONLY if every chunk of every projection completed without preemption.
                if (ok && !is_preempted()) {
                    k_moe_og_pf_tag<<<1, 1, 0, pf_stream>>>(d_tags + ly.tail * GGML_MOE_OG_PF_MAX_K + j,
                            og_pf_pack_tag((uint32_t) rec.stamp, rec.layer, e));
                    if (cudaGetLastError() != cudaSuccess) {
                        og_pf_count(&pf->stat_errors);
                    } else {
                        og_pf_count(&pf->stat_copied_experts);
                        og_pf_count(&pf->stat_copied_bytes, cbytes);
                    }
                } else if (ok) {
                    // Finished last chunk just as doorbell fired; skip tag write and record late preemption.
                    og_pf_count(&pf->stat_idle_preempted);
                    og_pf_count(&pf->stat_aborted_late);
                    halted = true;
                }
            }
            continue;
        }

        for (int j = 0; j < lim; ++j) {
            if (ggml_moe_og_load_acq(&pf->pause_req) || ggml_moe_og_load_acq(&pf->stop_req) ||
                    ggml_moe_og_load_acq(&pf->enabled) == 0) {
                break;
            }
            // Demand-first abort: if the GPU compute stream has already entered this layer (or moved past this stamp),
            // stop speculative copies immediately so PCIe bandwidth stays 100% free for demand misses.
            const uint64_t entered = ggml_moe_og_load_acq(&pf->entered_layer);
            const uint64_t ent_stamp = entered >> 16;
            const int32_t  ent_layer = (int32_t) (entered & 0xffff);
            if (ent_stamp > rec.stamp || (ent_stamp == rec.stamp && ent_layer == rec.layer)) {
                og_pf_count(&pf->stat_aborted_late, (uint64_t) (lim - j));
                break;
            }
            const int e = rec.experts[j];
            if (e < 0 || e >= ly.n_expert) {
                continue;
            }
            const int slot = ly.pf_base + set * slot_stride + j;
            bool ok = true;
            uint64_t cbytes = 0;
            for (int ip = 0; ip < ly.n_tensors; ++ip) {
                void * dst_ptr = (void *) (uintptr_t) (ly.bank_base[ip] + (uint64_t) slot * ly.bank_stride[ip]);
                const void * src_ptr = (const void *) (uintptr_t) (ly.host_base[ip] + (uint64_t) e * ly.host_stride[ip]);
                const size_t nbytes = (size_t) ly.copy_bytes[ip];
                if (!dst_ptr || !src_ptr || nbytes == 0 || ggml_cuda_moe_sparse_down_managed_overlap(dev, dst_ptr, nbytes)) {
                    ok = false;
                    break;
                }
                if (cudaMemcpyAsync(dst_ptr, src_ptr, nbytes, cudaMemcpyHostToDevice, pf_stream) != cudaSuccess) {
                    (void) cudaGetLastError();
                    og_pf_count(&pf->stat_errors);
                    ok = false;
                    break;
                }
                cbytes += nbytes;
            }
            if (ok) {
                k_moe_og_pf_tag<<<1, 1, 0, pf_stream>>>(d_tags + ly.tail * GGML_MOE_OG_PF_MAX_K + j,
                        og_pf_pack_tag((uint32_t) rec.stamp, rec.layer, e));
                if (cudaGetLastError() != cudaSuccess) {
                    og_pf_count(&pf->stat_errors);
                } else {
                    og_pf_count(&pf->stat_copied_experts);
                    og_pf_count(&pf->stat_copied_bytes, cbytes);
                }
            }
        }
    }
    (void) cudaStreamSynchronize(pf_stream);
    if (chunk_ev != nullptr) {
        (void) cudaEventDestroy(chunk_ev);
    }
    (void) cudaStreamDestroy(pf_stream);
    ggml_moe_og_store_rel(&pf->stopped, 1);
}

static bool og_pf_ensure_started(int dev, ggml_moe_og_pf_ring * pf) {
    if (!pf || ggml_moe_og_load_acq(&pf->stop_req) ||
            ggml_moe_og_load_acq(&pf->d_tags_ptr) == 0 || ggml_moe_og_load_acq(&pf->d_stamp_ptr) == 0) {
        return false;
    }
    if (ggml_moe_og_load_acq(&pf->worker_started) != 0) {
        return true;
    }
    std::lock_guard<std::mutex> lock(og_pf_start_mutex);
    if (ggml_moe_og_load_acq(&pf->worker_started) != 0) {
        return true;
    }
    try {
        std::thread(og_pf_worker_main, dev, pf).detach();
        ggml_moe_og_store_rel(&pf->worker_started, 1);
        return true;
    } catch (...) {
        ggml_moe_og_store_rel(&pf->enabled, 0);
        return false;
    }
}

void ggml_cuda_moe_og_slots(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ids  = dst->src[0];
    const ggml_tensor * map  = dst->src[1];
    ggml_tensor       * ctrl = dst->src[2];
    GGML_ASSERT(ggml_cuda_moe_og_supported(dst));
    GGML_ASSERT(ids->data != nullptr && map->data != nullptr && ctrl->data != nullptr && dst->data != nullptr);
    GGML_ASSERT((((uintptr_t) ctrl->data) & 7u) == 0u);

    const int32_t * p = (const int32_t *) dst->op_params;
    const int row = p[0], layer = p[1], n_slots = p[2], n_used = p[3], timeout_ms = p[4], op_mode = p[5];
    int64_t ring_i;
    memcpy(&ring_i, p + 6, sizeof(ring_i));
    auto * ring = (ggml_moe_og_ring *) (intptr_t) ring_i;

    if (op_mode == GGML_MOE_OG_MODE_CPU_JOIN) {
        const unsigned long long timeout_ns = (unsigned long long) (timeout_ms > 0 ? timeout_ms : 2000) * 1000000ULL;
        const int K1 = (int) dst->ne[0];
        const int n_routes = (int) (dst->ne[1] * dst->ne[2]);
        const int threads = K1 >= 256 ? 256 : 128;
        const uint64_t * d_layer_seq = dst->src[3] ? (const uint64_t *) dst->src[3]->data : nullptr;
        k_moe_og_cpu_join<<<n_routes, threads, 0, ctx.stream()>>>(
            (const float *) ids->data, (float *) dst->data, K1, n_routes, layer, d_layer_seq, ring, timeout_ns);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int n_ids    = (int) ggml_nelements(ids);
    const int n_expert = (int) map->ne[0];
    const int32_t * map_row = (const int32_t *) ((const char *) map->data + (size_t) row * map->nb[1]);

    if (op_mode == GGML_MOE_OG_MODE_EXACT_BEGIN || op_mode == GGML_MOE_OG_MODE_EXACT_WAIT ||
            op_mode == GGML_MOE_OG_MODE_EXACT_WAIT_UP || op_mode == GGML_MOE_OG_MODE_EXACT_WAIT_DOWN ||
            op_mode == GGML_MOE_OG_MODE_EXACT_VERIFY) {
        // Blocker #8: pre-launch bidirectional protocol gate — reject any ring not registered via host_alias_v2,
        // any mismatched protocol tag, any undersized ctrl buffer, or missing exact_ext in verify mode.
        const ggml_moe_og_ring * host_ring = og_v2_ring_lookup(ring);
        if (host_ring == nullptr || ggml_nbytes(ctrl) < GGML_MOE_OG_CTRL_BYTES_EXACT ||
                host_ring->proto_tag != GGML_MOE_OG_PROTO_TAG_V2 ||
                (op_mode == GGML_MOE_OG_MODE_EXACT_VERIFY && host_ring->exact_ext_ptr == 0ULL)) {
            GGML_ABORT("[ONEGRAPH] rejected incompatible exact-PF mode %d before launch (v2_ring=%d ctrl_bytes=%zu proto_tag=0x%llx ext=0x%llx)",
                    op_mode, host_ring != nullptr ? 1 : 0, (size_t) ggml_nbytes(ctrl),
                    host_ring != nullptr ? (unsigned long long) host_ring->proto_tag : 0ULL,
                    host_ring != nullptr ? (unsigned long long) host_ring->exact_ext_ptr : 0ULL);
        }
        if (op_mode == GGML_MOE_OG_MODE_EXACT_BEGIN) {
            ggml_cuda_moe_og_exact_begin(ctx, dst);
            return;
        }
        if (op_mode == GGML_MOE_OG_MODE_EXACT_WAIT) {
            ggml_cuda_moe_og_exact_wait(ctx, dst);
            return;
        }
        if (op_mode == GGML_MOE_OG_MODE_EXACT_WAIT_UP) {
            ggml_cuda_moe_og_exact_wait_up(ctx, dst);
            return;
        }
        if (op_mode == GGML_MOE_OG_MODE_EXACT_WAIT_DOWN) {
            ggml_cuda_moe_og_exact_wait_down(ctx, dst);
            return;
        }
        ggml_cuda_moe_og_exact_verify(ctx, dst);
        return;
    }

    if (op_mode == 1) {
        ggml_moe_og_pf_ring * pf = og_pf_lookup(ring);
        if (pf && ggml_moe_og_load_acq(&pf->enabled) != 0 && og_pf_ensure_started(ctx.device, pf)) {
            if (ids->type == GGML_TYPE_F32) {
                const ggml_tensor * remap = dst->src[3];
                const int32_t * remap_row = remap ? (const int32_t *) ((const char *) remap->data + (size_t) row * remap->nb[1]) : nullptr;
                k_moe_og_pf_submit_f32<<<1, 256, 0, ctx.stream()>>>((const float *) ids->data, (int) ids->ne[0], (int) ids->ne[1], map_row,
                    remap_row, n_expert, n_slots, (unsigned long long *) ctrl->data, ring, layer, n_used);
            } else {
                k_moe_og_pf_submit<<<1, 32, 0, ctx.stream()>>>((const int32_t *) ids->data, n_ids, map_row, n_expert,
                    n_slots, (unsigned long long *) ctrl->data, ring, layer, n_used);
            }
            CUDA_CHECK(cudaGetLastError());
        }
        return;
    }

    const unsigned long long timeout_ns = (unsigned long long) (timeout_ms > 0 ? timeout_ms : 10000) * 1000000ULL;

    int32_t * map_base = (int32_t *) map->data;
    const float * skip_w = nullptr;
    float skip_budget = 0.0f;
    int skip_rank_floor = 1;
    if (dst->src[3] != nullptr) { // ONEGRAPH skip: inline cold-route drop in k_moe_og_publish (no pool alloc / stream race)
        skip_w = (const float *) dst->src[3]->data;
        memcpy(&skip_budget, p + 10, sizeof(skip_budget));
        skip_rank_floor = p[11];
    }
    const float * x_latent = nullptr;
    int x_n_embd = 0;
    uint64_t * d_layer_seq = nullptr;
    if (dst->src[4] != nullptr) {
        x_latent = (const float *) dst->src[4]->data;
        x_n_embd = (int) dst->src[4]->ne[0];
    }
    if (dst->src[5] != nullptr) {
        d_layer_seq = (uint64_t *) dst->src[5]->data;
    }
    const int32_t skip_joint_word = p[12];
    const int skip_jmode = ggml_moe_og_skip_joint_mode(skip_joint_word);
    const int32_t * partner_ids = nullptr;
    const int32_t * partner_map_row = nullptr;
    int partner_n_slots = 0;
    float self_bytes = 1.0f;
    float partner_bytes = 1.0f;
    if (skip_jmode == GGML_MOE_OG_SKIP_MODE_LEADER && dst->src[6] != nullptr) {
        const int32_t p_row = ggml_moe_og_skip_partner_row(skip_joint_word);
        partner_ids = (const int32_t *) dst->src[6]->data;
        partner_map_row = (const int32_t *) ((const char *) map->data + (size_t) p_row * map->nb[1]);
        partner_n_slots = p[13];
        memcpy(&self_bytes, p + 14, sizeof(self_bytes));
        memcpy(&partner_bytes, p + 15, sizeof(partner_bytes));
    }
    const int threads = n_ids > GGML_MOE_OG_MAX_IDS ? GGML_MOE_OG_RECORD_IDS : GGML_MOE_OG_MAX_IDS;
    ggml_moe_og_pf_ring * pf_idle = og_pf_lookup(ring);
    const int idle_pf = pf_idle != nullptr && ggml_moe_og_load_acq(&pf_idle->idle_mode) != 0 ? 1 : 0;
    k_moe_og_publish<<<1, threads, 0, ctx.stream()>>>((const int32_t *) ids->data, n_ids, n_used, map_row, row, n_expert,
        n_slots, (unsigned long long *) ctrl->data, ring, layer, (int32_t *) dst->data, timeout_ns,
        skip_w, skip_budget, skip_rank_floor, idle_pf, x_latent, x_n_embd, d_layer_seq,
        skip_joint_word, partner_ids, partner_map_row, partner_n_slots, self_bytes, partner_bytes);
    CUDA_CHECK(cudaGetLastError());
    const ggml_cuda_msd_cm_table * cm_tab = ggml_cuda_moe_sparse_down_cm_table(ctx.device);
    if (op_mode == GGML_MOE_OG_EARLY) {
        static_assert(3*((GGML_MOE_OG_MAX_COPY + 63)/64) <= 128, "one thread per descriptor word");
        k_moe_og_apply<true><<<64, 128, 0, ctx.stream()>>>((const int32_t *) ids->data, n_ids, map_base, row, n_expert, n_slots,
            (const unsigned long long *) ctrl->data, ring, (int32_t *) dst->data, cm_tab);
    } else {
        k_moe_og_apply<false><<<64, 128, 0, ctx.stream()>>>((const int32_t *) ids->data, n_ids, map_base, row, n_expert, n_slots,
            (const unsigned long long *) ctrl->data, ring, (int32_t *) dst->data, cm_tab);
    }
    CUDA_CHECK(cudaGetLastError());
    if (idle_pf) {
        k_moe_og_pf_idle_open<<<1, 1, 0, ctx.stream()>>>((const unsigned long long *) ctrl->data, ring);
        CUDA_CHECK(cudaGetLastError());
    }
}

static size_t og_page_size() {
#if defined(_WIN32)
    SYSTEM_INFO si = {};
    GetSystemInfo(&si);
    return si.dwPageSize ? (size_t) si.dwPageSize : 4096;
#else
    static const long page = sysconf(_SC_PAGESIZE);
    return page > 0 ? (size_t) page : 4096;
#endif
}

struct og_pin {
    uintptr_t base;
    size_t size;  // page-aligned registration size
    bool   owned; // cudaHostRegister was done here
};

struct og_dev_guard {
    int  dev;
    bool restore;
    ~og_dev_guard() {
        if (restore) {
            ggml_cuda_set_device(dev);
        }
    }
};

static std::mutex og_pin_mutex;
static std::map<uintptr_t, og_pin> og_pins; // release token -> registration
static uintptr_t og_next_token = 1;

// caller holds og_pin_mutex
// Reject overlaps with ONEGRAPH-owned registrations so ONEGRAPH never borrows a range it will later
// unregister itself, while allowing multiple contexts to borrow model-owned pins (owned == false).
static bool og_pin_overlaps_owned(uintptr_t begin, uintptr_t end) {
    for (const auto & entry : og_pins) {
        const auto & pin = entry.second;
        if (pin.owned && pin.base < end && begin < pin.base + pin.size) {
            return true;
        }
    }
    return false;
}

void * ggml_backend_cuda_moe_og_pin_alias(ggml_backend_t backend, void * ptr, size_t size, void ** dev) {
    if (!backend || !ggml_backend_is_cuda(backend) || !ptr || size == 0 || dev == nullptr) {
        return nullptr;
    }
    *dev = nullptr;
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    int prev_dev = ctx->device;
    const bool restore_dev = cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != ctx->device;
    if (!restore_dev) {
        (void) cudaGetLastError();
    }
    og_dev_guard guard { prev_dev, restore_dev };
    ggml_cuda_set_device(ctx->device);

    // CUDA registers whole pages: cover the requested range
    const size_t page = og_page_size();
    const uintptr_t begin = (uintptr_t) ptr;
    if (size > UINTPTR_MAX - begin || begin + size > UINTPTR_MAX - (page - 1)) {
        return nullptr;
    }
    const uintptr_t base = begin & ~(uintptr_t) (page - 1);
    const uintptr_t end = (begin + size + page - 1) & ~(uintptr_t) (page - 1);
    if (end < begin + size) {
        return nullptr;
    }
    const size_t rsize = end - base;

    std::lock_guard<std::mutex> lock(og_pin_mutex);
    if (og_pin_overlaps_owned(base, end)) {
        GGML_LOG_WARN("%s: %.1f MiB at %p overlaps a range this ONEGRAPH already pinned\n", __func__,
                size/1048576.0, ptr);
        return nullptr;
    }

    uintptr_t token = og_next_token++;
    if (token == 0) { // 0 is the null token
        token = og_next_token++;
    }

    bool owned = true;
    void * dev_ptr = nullptr;
    // A fully covered range in the tracked host-pin registry (and not owned by ONEGRAPH, verified
    // above) is borrowed through its device alias without re-registering. The registry owner is
    // the model's host expert arena: it keeps the registration across host restores so published
    // aliases stay valid, and this context is destroyed before the model. ONEGRAPH never
    // unregisters it. No endpoint probe is used.
    if (ggml_cuda_host_pin_contains(ptr, size)) {
        cudaPointerAttributes attr = {};
        if (cudaPointerGetAttributes(&attr, ptr) == cudaSuccess && attr.type == cudaMemoryTypeHost &&
                attr.devicePointer != nullptr) {
            owned = false;
            dev_ptr = attr.devicePointer;
        } else {
            (void) cudaGetLastError();
            GGML_LOG_WARN("%s: already registered %.1f MiB at %p has no device alias\n", __func__,
                    size/1048576.0, ptr);
            return nullptr;
        }
    } else {
        int ro = 0;
        if (cudaDeviceGetAttribute(&ro, cudaDevAttrHostRegisterReadOnlySupported, ctx->device) != cudaSuccess) {
            (void) cudaGetLastError();
            ro = 0;
        }
        // read-only registration covers read-only file mappings; fall back for anonymous memory
        const unsigned int flags = cudaHostRegisterPortable | cudaHostRegisterMapped;
        cudaError_t err = ggml_cuda_host_register((void *) base, rsize, flags | (ro ? cudaHostRegisterReadOnly : 0));
        if (err != cudaSuccess && ro) {
            (void) cudaGetLastError();
            err = ggml_cuda_host_register((void *) base, rsize, flags);
        }
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_WARN("%s: cannot register %.1f MiB (read-only registration %s): %s\n", __func__, size/1048576.0,
                    ro ? "supported" : "not supported", cudaGetErrorString(err));
            return nullptr;
        }
        void * dalign = nullptr;
        if (cudaHostGetDevicePointer(&dalign, (void *) base, 0) != cudaSuccess || dalign == nullptr) {
            (void) cudaGetLastError();
            ggml_cuda_host_unregister((void *) base);
            GGML_LOG_WARN("%s: registered memory has no device alias\n", __func__);
            return nullptr;
        }
        dev_ptr = (void *) ((uintptr_t) dalign + (begin - base));
    }

    bool saved = false;
    try {
        saved = og_pins.emplace(token, og_pin{ base, rsize, owned }).second;
    } catch (const std::bad_alloc &) {
        // The caller has no token yet, so the registration must be rolled back here.
    }
    if (!saved) {
        if (owned) {
            ggml_cuda_host_unregister((void *) base);
        }
        return nullptr;
    }
    *dev = dev_ptr;
    GGML_LOG_INFO("%s: page-locked %.1f MiB, %s device address (%s)\n", __func__, size/1048576.0,
            ptr == *dev ? "same" : "mapped", owned ? "registered here" : "borrowed");
    return (void *) token;
}

void ggml_backend_cuda_moe_og_unpin_token(void * token) {
    if (token == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(og_pin_mutex);
    const auto found = og_pins.find((uintptr_t) token);
    if (found == og_pins.end()) {
        return; // not a live token: a repeated release must not touch another registration
    }
    const og_pin pin = found->second;
    og_pins.erase(found);
    if (pin.owned) {
        ggml_cuda_host_unregister((void *) pin.base);
    }
}

// The caller passes one complete mapped host allocation (the ring) and its size, so the base
// attributes describe the whole allocation. No endpoint probe is used.
void * ggml_backend_cuda_moe_og_host_alias(ggml_backend_t backend, void * ptr, size_t size) {
    if (!backend || !ggml_backend_is_cuda(backend) || !ptr || size == 0) {
        return nullptr;
    }
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    int prev_dev = ctx->device;
    const bool restore_dev = cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != ctx->device;
    if (!restore_dev) {
        (void) cudaGetLastError();
    }
    og_dev_guard guard { prev_dev, restore_dev };
    ggml_cuda_set_device(ctx->device);
    cudaPointerAttributes attr = {};
    if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (attr.type != cudaMemoryTypeHost || attr.devicePointer == nullptr) {
        return nullptr;
    }
    return attr.devicePointer;
}
