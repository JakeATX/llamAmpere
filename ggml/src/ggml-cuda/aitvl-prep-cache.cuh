#pragma once

// =================================================================================================
// CUDA-graph-safe 2-slot content-hashed activation-prep cache for Vernier low-bit formats (N=1..512).
//
// Keys each slot on:
//   (device, ctx_id, stream, epoch, src1_tensor, input_ptr, N, K, layout, sign_hash)
//
// Sibling projections (Q/K/V, gate/up) sharing the same input activation tensor, shape, layout,
// and H256 sign-vector hash skip redundant H256 rotation + INT8 quantization launches.
//
// MANDATORY CUDA-GRAPH SAFETY:
//   Checks cudaStreamIsCapturing(stream, &cap_status) on every lookup and ALWAYS bypasses the cache
//   whenever cap_status != cudaStreamCaptureStatusNone (or if the query fails). Because capture
//   records a fresh prep launch into caller scratch, replay never reads stale activations.
//
// Kill switch: GGML_CUDA_AITVL_PREP_CACHE=0 (default ON).
// =================================================================================================

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <vector>

namespace aitvl_pc {

static constexpr int MAX_STREAM_BUCKETS = 32;
static constexpr int SLOTS_PER_BUCKET   = 2;
static constexpr int64_t MAX_CACHED_N   = 512;
static constexpr size_t MAX_SLOT_BYTES  = 32u << 20; // 32 MiB cap per slot

enum prep_layout : int {
    LAYOUT_NATURAL  = 0, // Xq [N, K] int8 row-major, Xd/Xs [N, n_h256]
    LAYOUT_DUP_U32  = 1, // Xq_dup [N, K/2] uint32 [x0,x0,x1,x1], Xd/Xs [N, n_h256]
    LAYOUT_TRANS_8  = 2, // Xq_T [K/4, 8] uint32, Xd/Xs [n_h256, 8] (N <= 8)
    LAYOUT_TRANS_16 = 3, // Chunked Xq_T [n_chunks][K/4, 16] uint32, Xd/Xs [n_chunks][n_h256, 16]
    LAYOUT_DUP_ALT  = 4, // Xq_alt [N, K/2] uint32 [x0,x1,x0,x1], Xd/Xs [N, n_h256] (AIT25V2)
};

inline bool env_enabled() {
    static const bool v = []() {
        const char * e = std::getenv("GGML_CUDA_AITVL_PREP_CACHE");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return v;
}

inline uint64_t sign_hash_fnv1a(const uint32_t * words, size_t n_words) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n_words; ++i) {
        uint32_t w = words[i];
        for (int b = 0; b < 4; ++b) {
            h ^= (uint64_t) ((w >> (b * 8)) & 0xFFu);
            h *= 1099511628211ULL;
        }
    }
    return h;
}

inline uint64_t default_sign_hash() {
    static const uint64_t h = []() {
        static const uint32_t s[8] = {
            0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
        };
        return sign_hash_fnv1a(s, 8);
    }();
    return h;
}

inline size_t align256(size_t x) {
    constexpr size_t mask = size_t(255);
    if (x > std::numeric_limits<size_t>::max() - mask) return 0;
    return (x + mask) & ~mask;
}

inline bool checked_mul(size_t a, size_t b, size_t & out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool checked_add(size_t a, size_t b, size_t & out) {
    if (a > std::numeric_limits<size_t>::max() - b) return false;
    out = a + b;
    return true;
}

inline size_t layout_bytes(int layout, int64_t N, int64_t K, size_t & xq_b, size_t & xd_b) {
    if (N <= 0 || K <= 0) return 0;
    const size_t n_h256 = (size_t) (K >> 8);
    size_t raw_xq = 0, raw_xd = 0, two_xd = 0, total = 0;
    if (layout == LAYOUT_NATURAL) {
        if (!checked_mul((size_t) N, (size_t) K, raw_xq)) return 0;
        if (!checked_mul((size_t) N, n_h256, raw_xd) || !checked_mul(raw_xd, sizeof(float), raw_xd)) return 0;
        xq_b = align256(raw_xq);
        xd_b = align256(raw_xd);
        if (xq_b == 0 || xd_b == 0 || !checked_mul(xd_b, 2u, two_xd) || !checked_add(xq_b, two_xd, total)) return 0;
        return total;
    }
    if (layout == LAYOUT_DUP_U32 || layout == LAYOUT_DUP_ALT) {
        if (!checked_mul((size_t) N, (size_t) K, raw_xq) || !checked_mul(raw_xq, 2u, raw_xq)) return 0;
        if (!checked_mul((size_t) N, n_h256, raw_xd) || !checked_mul(raw_xd, sizeof(float), raw_xd)) return 0;
        xq_b = align256(raw_xq);
        xd_b = align256(raw_xd);
        if (xq_b == 0 || xd_b == 0 || !checked_mul(xd_b, 2u, two_xd) || !checked_add(xq_b, two_xd, total)) return 0;
        return total;
    }
    if (layout == LAYOUT_TRANS_8) {
        if (!checked_mul(8u, (size_t) K, raw_xq)) return 0;
        if (!checked_mul(8u, n_h256, raw_xd) || !checked_mul(raw_xd, sizeof(float), raw_xd)) return 0;
        xq_b = align256(raw_xq);
        xd_b = align256(raw_xd);
        if (xq_b == 0 || xd_b == 0 || !checked_mul(xd_b, 2u, two_xd) || !checked_add(xq_b, two_xd, total)) return 0;
        return total;
    }
    // LAYOUT_TRANS_16 (chunked by 16 tokens)
    const size_t n_chunks = (size_t) ((N + 15) / 16);
    if (!checked_mul(16u, (size_t) K, raw_xq)) return 0;
    if (!checked_mul(16u, n_h256, raw_xd) || !checked_mul(raw_xd, sizeof(float), raw_xd)) return 0;
    xq_b = align256(raw_xq);
    xd_b = align256(raw_xd);
    size_t per_chunk = 0;
    if (xq_b == 0 || xd_b == 0 || !checked_mul(xd_b, 2u, two_xd) || !checked_add(xq_b, two_xd, per_chunk)) return 0;
    if (!checked_mul(n_chunks, per_chunk, total)) return 0;
    return total;
}

struct cache_key {
    int          dev       = -1;
    uint64_t     ctx_id    = 0;
    cudaStream_t stream    = nullptr;
    uint64_t     epoch     = 0;
    const void * src1      = nullptr;
    const float * data     = nullptr;
    int64_t      N         = 0;
    int64_t      K         = 0;
    uint64_t     sign_hash = 0;
    bool         valid     = false;
};

struct cache_view {
    uint8_t * base       = nullptr;
    size_t    xq_b       = 0;
    size_t    xd_b       = 0;
    bool      hit        = false;
    bool      from_cache = false;
};

struct cache_stats {
    uint64_t hits     = 0;
    uint64_t misses   = 0;
    uint64_t bypasses = 0;
    uint64_t evicts   = 0;
};

struct cache_state {
    struct slot_entry {
        uint8_t *    ptr       = nullptr;
        size_t       cap       = 0;
        uint64_t     ctx_id    = 0;
        uint64_t     epoch     = 0;
        const void * src1      = nullptr;
        const float * data     = nullptr;
        int64_t      N         = 0;
        int64_t      K         = 0;
        int          layout    = -1;
        uint64_t     sign_hash = 0;
        uint64_t     last_use  = 0;
    };
    struct stream_bucket {
        int          dev    = -1;
        cudaStream_t stream = nullptr;
        slot_entry   slots[SLOTS_PER_BUCKET];
    };
    std::mutex mtx;
    stream_bucket buckets[MAX_STREAM_BUCKETS];
    int n_buckets = 0;
    uint64_t tick = 0;
    std::vector<uint8_t *> retired;
    std::atomic<uint64_t> hits{0};
    std::atomic<uint64_t> misses{0};
    std::atomic<uint64_t> bypasses{0};
    std::atomic<uint64_t> evicts{0};
};

inline cache_state & state() {
    static cache_state st;
    return st;
}

inline cache_stats get_stats() {
    auto & st = state();
    return {
        st.hits.load(std::memory_order_relaxed),
        st.misses.load(std::memory_order_relaxed),
        st.bypasses.load(std::memory_order_relaxed),
        st.evicts.load(std::memory_order_relaxed),
    };
}

inline void reset_stats() {
    auto & st = state();
    st.hits.store(0, std::memory_order_relaxed);
    st.misses.store(0, std::memory_order_relaxed);
    st.bypasses.store(0, std::memory_order_relaxed);
    st.evicts.store(0, std::memory_order_relaxed);
}

// Validate key against actual input pointer X, capture status, and bounds.
// CONTRACT: Caller guarantees X is not mutated in-place between sibling lookups in the same epoch
// (or calls invalidate_stream() upon mutation). Cross-epoch reuse is separated by key->epoch.
inline bool key_eligible(
        const cache_key * key, int layout, int64_t N, int64_t K, const float * X,
        cudaStream_t stream, size_t & xq_b, size_t & xd_b, size_t & need) {
    if (!env_enabled() || key == nullptr || !key->valid ||
            N < 1 || N > MAX_CACHED_N || K <= 0 || (K & 255) != 0 ||
            X == nullptr || key->data != X || key->src1 == nullptr || key->sign_hash == 0 ||
            key->N != N || key->K != K || key->stream != stream) {
        if (key != nullptr && key->valid) {
            state().bypasses.fetch_add(1, std::memory_order_relaxed);
        }
        return false;
    }
    if (layout == LAYOUT_TRANS_8 && N > 8) {
        state().bypasses.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    // MANDATORY CUDA-GRAPH SAFETY: never read or write shared cache during capture (or invalidated capture).
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_st);
    if (cap_err != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        state().bypasses.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    int cur_dev = -1;
    if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev != key->dev) {
        state().bypasses.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    need = layout_bytes(layout, N, K, xq_b, xd_b);
    if (need == 0 || need > MAX_SLOT_BYTES) {
        state().bypasses.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    return true;
}

// Read-only lookup: NEVER installs or mutates a slot on miss (prevents publishing uninitialized
// cache entries when caller chooses a fused-prep kernel instead of running k_prep!).
inline cache_view lookup(
        const cache_key * key, int layout, int64_t N, int64_t K, const float * X, cudaStream_t stream) {
    cache_view v;
    size_t xq_b = 0, xd_b = 0, need = 0;
    if (!key_eligible(key, layout, N, K, X, stream, xq_b, xd_b, need)) {
        return v;
    }
    auto & st = state();
    std::lock_guard<std::mutex> lk(st.mtx);
    for (int i = 0; i < st.n_buckets; ++i) {
        if (st.buckets[i].dev == key->dev && st.buckets[i].stream == stream) {
            for (int j = 0; j < SLOTS_PER_BUCKET; ++j) {
                auto & e = st.buckets[i].slots[j];
                if (e.ptr != nullptr && e.cap >= need &&
                        e.ctx_id == key->ctx_id && e.epoch == key->epoch &&
                        e.src1 == key->src1 && e.data == X &&
                        e.N == N && e.K == K && e.layout == layout &&
                        e.sign_hash == key->sign_hash) {
                    e.last_use = ++st.tick;
                    v.base = e.ptr;
                    v.xq_b = xq_b;
                    v.xd_b = xd_b;
                    v.hit = true;
                    v.from_cache = true;
                    st.hits.fetch_add(1, std::memory_order_relaxed);
                    return v;
                }
            }
            break;
        }
    }
    return v;
}

// Reserve and publish a cache slot immediately before launching k_prep into v.base.
// Must ONLY be called when the caller is guaranteed to launch k_prep into v.base when !v.hit.
inline cache_view acquire(
        const cache_key * key, int layout, int64_t N, int64_t K, const float * X, cudaStream_t stream) {
    cache_view v;
    size_t xq_b = 0, xd_b = 0, need = 0;
    if (!key_eligible(key, layout, N, K, X, stream, xq_b, xd_b, need)) {
        return v;
    }
    auto & st = state();
    std::lock_guard<std::mutex> lk(st.mtx);
    int bidx = -1;
    for (int i = 0; i < st.n_buckets; ++i) {
        if (st.buckets[i].dev == key->dev && st.buckets[i].stream == stream) {
            bidx = i;
            break;
        }
    }
    if (bidx < 0) {
        if (st.n_buckets >= MAX_STREAM_BUCKETS) {
            st.bypasses.fetch_add(1, std::memory_order_relaxed);
            return v;
        }
        bidx = st.n_buckets++;
        st.buckets[bidx].dev = key->dev;
        st.buckets[bidx].stream = stream;
    }

    auto & slots = st.buckets[bidx].slots;
    for (int i = 0; i < SLOTS_PER_BUCKET; ++i) {
        auto & e = slots[i];
        if (e.ptr != nullptr && e.cap >= need &&
                e.ctx_id == key->ctx_id && e.epoch == key->epoch &&
                e.src1 == key->src1 && e.data == X &&
                e.N == N && e.K == K && e.layout == layout &&
                e.sign_hash == key->sign_hash) {
            e.last_use = ++st.tick;
            v.base = e.ptr;
            v.xq_b = xq_b;
            v.xd_b = xd_b;
            v.hit = true;
            v.from_cache = true;
            st.hits.fetch_add(1, std::memory_order_relaxed);
            return v;
        }
    }

    // Prefer empty or stale-epoch slot, else LRU among the 2 slots.
    int pick = 0;
    for (int i = 0; i < SLOTS_PER_BUCKET; ++i) {
        if (slots[i].ptr == nullptr || slots[i].epoch != key->epoch || slots[i].ctx_id != key->ctx_id) {
            pick = i;
            break;
        }
        if (slots[i].last_use < slots[pick].last_use) {
            pick = i;
        }
    }

    auto & e = slots[pick];
    if (e.ptr != nullptr && e.epoch == key->epoch && e.ctx_id == key->ctx_id) {
        st.evicts.fetch_add(1, std::memory_order_relaxed);
    }
    if (e.cap < need) {
        const size_t grow = std::min(MAX_SLOT_BYTES, std::max(need, e.cap * 2u));
        uint8_t * np = nullptr;
        const cudaError_t alloc_err = cudaMalloc(&np, grow);
        if (alloc_err != cudaSuccess || np == nullptr) {
            if (alloc_err == cudaErrorMemoryAllocation) (void) cudaGetLastError();
            st.bypasses.fetch_add(1, std::memory_order_relaxed);
            return v;
        }
        if (e.ptr != nullptr) {
            // Retire instead of freeing so any asynchronous consumer cannot race on freed memory.
            st.retired.push_back(e.ptr);
        }
        e.ptr = np;
        e.cap = grow;
    }
    e.ctx_id    = key->ctx_id;
    e.epoch     = key->epoch;
    e.src1      = key->src1;
    e.data      = X;
    e.N         = N;
    e.K         = K;
    e.layout    = layout;
    e.sign_hash = key->sign_hash;
    e.last_use  = ++st.tick;

    v.base = e.ptr;
    v.xq_b = xq_b;
    v.xd_b = xd_b;
    v.hit = false;
    v.from_cache = true;
    st.misses.fetch_add(1, std::memory_order_relaxed);
    return v;
}

// Explicit invalidation hook (e.g., if a caller or test mutates inputs inside the same epoch).
inline void invalidate_stream(int dev, cudaStream_t stream) {
    auto & st = state();
    std::lock_guard<std::mutex> lk(st.mtx);
    for (int i = 0; i < st.n_buckets; ++i) {
        if (st.buckets[i].dev == dev && st.buckets[i].stream == stream) {
            for (int j = 0; j < SLOTS_PER_BUCKET; ++j) {
                st.buckets[i].slots[j].src1 = nullptr;
                st.buckets[i].slots[j].data = nullptr;
                st.buckets[i].slots[j].layout = -1;
            }
        }
    }
}

} // namespace aitvl_pc
