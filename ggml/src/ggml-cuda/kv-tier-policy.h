#pragma once

// Pure rules of the Dynamic Tiered KV cache (no CUDA calls), shared by the kernels and host code of kv-tier-buf.cu and by the CPU unit tests.

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#    define GGML_KV_TIER_HD __host__ __device__
#else
#    define GGML_KV_TIER_HD
#endif

// A unit that finds the stage full stays at table = -1, so every further row or head that selects it in the same resolve routes it again. Only the first one counts.
GGML_KV_TIER_HD static inline bool ggml_kv_tier_overflow_is_new(uint32_t last_epoch, uint32_t epoch) {
    return last_epoch != epoch;
}

// Units the resolves read from the host master: copied to a hot slot, copied to the stage, or read in place because the stage was full.
GGML_KV_TIER_HD static inline uint64_t ggml_kv_tier_demand_misses(uint64_t hot_pcie, uint64_t staged_pcie, uint64_t stage_overflow) {
    return hot_pcie + staged_pcie + stage_overflow;
}

// Cross-layer prefetch (LLAMA_LSA_J3_XLAYER): strips a layer may stage ahead of its own resolve. It only gets stage slots that the layer's own misses are not expected to need, so a wrong guess never pushes a miss out of the stage.
GGML_KV_TIER_HD static inline uint32_t ggml_kv_tier_xlayer_k(uint32_t k_max, uint32_t stage_n, uint32_t expected_demand, uint32_t safety) {
    const uint64_t used = uint64_t(expected_demand) + safety;
    const uint32_t room = used >= stage_n ? 0u : uint32_t(stage_n - used);
    return k_max < room ? k_max : room;
}

// Expected stage demand of a layer in 1/16 strips. Rises to a new peak at once, falls by an eighth of the gap per resolve.
GGML_KV_TIER_HD static inline uint32_t ggml_kv_tier_demand_ema(uint32_t ema_q4, uint32_t demand) {
    const uint32_t d = demand * 16u;
    return d >= ema_q4 ? d : ema_q4 - (ema_q4 - d + 7u) / 8u;
}

// The same in whole strips, rounded up. A layer without a resolve so far counts as a full stage: no prefetch yet.
GGML_KV_TIER_HD static inline uint32_t ggml_kv_tier_expected_demand(uint32_t ema_q4, bool seen, uint32_t stage_n) {
    return seen ? (ema_q4 + 15u) / 16u : stage_n;
}

// Score-margin gate over the 256 score bins, bin 0 = the weakest strip the source layer picked, bin 255 = its best: lowest bin that passes, 256 = none. Without a spread no strip stands out, so nothing passes a margin above 0.
GGML_KV_TIER_HD static inline uint32_t ggml_kv_tier_margin_bin(float margin, bool has_spread) {
    if (!(margin > 0.0f)) {
        return 0u;
    }
    if (!has_spread) {
        return 256u;
    }
    const float    b = margin * 255.0f;
    const uint32_t t = b >= 255.0f ? 255u : uint32_t(b);
    return t < 255u && float(t) < b ? t + 1u : t;
}

// Host PCIe traffic of the strips: every demand miss, and the prefetched strips that did not come from probation.
static inline uint64_t ggml_kv_tier_net_pcie_bytes(uint64_t demand_misses, uint64_t pf_issued, uint64_t pf_from_probation, uint64_t strip_bytes) {
    return (demand_misses + pf_issued - (pf_from_probation < pf_issued ? pf_from_probation : pf_issued)) * strip_bytes;
}

// net_pcie_bytes minus the estimate without prefetch and probation, where every hit of either would have been a demand miss. Negative = traffic saved.
static inline int64_t ggml_kv_tier_pcie_delta_bytes(uint64_t net_pcie_bytes, uint64_t demand_misses, uint64_t probation_hits, uint64_t pf_hits, uint64_t strip_bytes) {
    return int64_t(net_pcie_bytes) - int64_t((demand_misses + probation_hits + pf_hits) * strip_bytes);
}

// Share of the resolved prefetches that the target layer read. Only strips without a VRAM copy are prefetched, so this is the precision on cold strips.
static inline double ggml_kv_tier_pf_precision(uint64_t pf_hits, uint64_t pf_waste) {
    return pf_hits + pf_waste > 0 ? double(pf_hits) / double(pf_hits + pf_waste) : 0.0;
}

// 2-hit admission: a miss takes a hot slot when the unit was also selected at most this many resolves ago. LLAMA_KV_TIER_ADMIT_WIN sets it (0 = derive it from protect). It never changes which slots may be evicted: that is protect alone.
GGML_KV_TIER_HD static inline uint32_t ggml_kv_tier_admit_window(uint32_t protect, uint32_t admit_win) {
    return admit_win > 0u ? admit_win : (protect < 1u ? 2u : protect + 1u);
}

// Probation: a ring of n unit slots per layer in VRAM that keeps the units which were just read from the host master or evicted from a hot slot. A later miss of such a unit is copied from here instead of from the host.
// An entry is only usable while rec_gen of its record is the one it was saved with. Every seal and host write of a record increments rec_gen (kv_tier_refresh_kernel), so a rewritten record can never be served from here. Only sealed records are ever selected, so partial tail units never enter.
// A resolve first finds its sources and stamps them, then inserts; insertion skips stamped slots, so no slot is read and overwritten in one resolve.
struct ggml_kv_tier_probation {
    char     * data    = nullptr; // [n * strip_bytes]
    int32_t  * map     = nullptr; // [total_units] slot + 1 of the unit, 0 = none
    int32_t  * tag     = nullptr; // [n] unit + 1, 0 = empty
    uint32_t * gen     = nullptr; // [n] rec_gen of the record when the unit was saved
    uint32_t * stamp   = nullptr; // [n] epoch of the last resolve that copied from the slot
    int32_t  * src     = nullptr; // [n] where this resolve saves the slot from: 0 nothing, k + 1 hot slot k, -(k + 1) stage slot k
    int32_t  * ev_unit = nullptr; // [n] units this resolve evicted from hot slots
    int32_t  * ev_slot = nullptr; // [n] and the hot slots they leave
    uint32_t * hand    = nullptr; // [1] next ring position
    uint32_t   n       = 0;       // 0 = off
};

constexpr uint32_t GGML_KV_TIER_PROBATION_ALIGN = 256;

GGML_KV_TIER_HD static inline uint32_t ggml_kv_tier_fetch_add(uint32_t * p, uint32_t v) {
#if defined(__CUDA_ARCH__)
    return atomicAdd(p, v);
#else
    const uint32_t old = *p;
    *p += v;
    return old;
#endif
}

GGML_KV_TIER_HD static inline void ggml_kv_tier_clear_if(int32_t * p, int32_t expected) {
#if defined(__CUDA_ARCH__)
    atomicCAS(p, expected, 0);
#else
    if (*p == expected) {
        *p = 0;
    }
#endif
}

// Slot that holds the current bytes of `unit`, -1 if none.
GGML_KV_TIER_HD static inline int32_t ggml_kv_tier_probation_find(const ggml_kv_tier_probation & pb, int32_t unit, uint32_t rec_gen) {
    if (pb.n == 0u) {
        return -1;
    }
    const int32_t s = pb.map[unit] - 1;
    return s >= 0 && pb.tag[s] == unit + 1 && pb.gen[s] == rec_gen ? s : -1;
}

// Take the next ring slot that is not a source of this resolve. `cursor` starts at 0 in every resolve and is shared by all threads, so a slot is handed out at most once per resolve. Returns -1 when the ring is used up.
GGML_KV_TIER_HD static inline int32_t ggml_kv_tier_probation_insert(const ggml_kv_tier_probation & pb, uint32_t * cursor,
        int32_t unit, uint32_t rec_gen, int32_t src, uint32_t epoch, bool * evicted) {
    for (;;) {
        const uint32_t t = ggml_kv_tier_fetch_add(cursor, 1u);
        if (t >= pb.n) {
            return -1;
        }
        const int32_t s = int32_t((pb.hand[0] + t) % pb.n);
        if (pb.stamp[s] == epoch) {
            continue;
        }
        const int32_t old = pb.tag[s];
        *evicted = old > 0;
        if (old > 0) {
            ggml_kv_tier_clear_if(pb.map + (old - 1), s + 1);
        }
        pb.tag[s]    = unit + 1;
        pb.gen[s]    = rec_gen;
        pb.src[s]    = src;
        pb.map[unit] = s + 1;
        return s;
    }
}

// Bytes one layer needs: the unit slots and the index. Zero for n = 0.
static inline size_t ggml_kv_tier_probation_layer_bytes(uint32_t n, size_t total_units, size_t strip_bytes) {
    if (n == 0u) {
        return 0;
    }
    auto pad = [](size_t b) { return (b + GGML_KV_TIER_PROBATION_ALIGN - 1) / GGML_KV_TIER_PROBATION_ALIGN * GGML_KV_TIER_PROBATION_ALIGN; };
    return pad(n * strip_bytes) + pad(total_units * sizeof(int32_t)) + 6 * pad(n * sizeof(uint32_t)) + GGML_KV_TIER_PROBATION_ALIGN;
}
