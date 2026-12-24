#pragma once

#include "ai4_v3_encode.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

struct ai4_v3_tile_diag {
    const std::vector<float> * host = nullptr;
    float * device = nullptr;
};

static inline bool aif25_fast_enc_parse(const char * env) {
    return !(env && std::strcmp(env, "0") == 0);
}

inline bool aif25_fast_enc_enabled() {
    const bool enabled = aif25_fast_enc_parse(std::getenv("LLAMA_AIF25_FAST_ENC"));
    if (!enabled) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true, std::memory_order_relaxed)) {
            fprintf(stderr, "[ai4-v3-encode] LLAMA_AIF25_FAST_ENC=0: AIF25 fast encoder path disabled; using full-history fallback\n");
        }
    }
    return enabled;
}

static inline const std::vector<float> & ai4_v3_aitk_diagonal(const ai4_v3_hess_plan & plan, bool use_blk8) {
    return use_blk8 && !plan.D_tile8_blk8.empty() ? plan.D_tile8_blk8 : plan.D_tile8;
}

static inline bool aif25_needs_full_history(const float * diag) {
    if (diag) {
        for (int i = 0; i < 128; ++i) {
            if (diag[i] < 0.0f) return true;
        }
    }
    return false;
}

// A caller-supplied AITk plan can put the BLK8 diagonal in the ordinary slot even when sbw is zero.
static inline bool aif25_chunk_diagonal(
        const ai4_v3_tile_diag & base, const ai4_v3_tile_diag & sub16, int sbw, size_t ch,
        const float * & device, bool & full_history, bool fast_enc = true,
        const ai4_v3_tile_diag * sub8 = nullptr) {
    const auto * diag = sbw == 0 ? &base : (sbw == 16 ? &sub16 : (sbw == 8 ? sub8 : nullptr));
    device = nullptr;
    full_history = !fast_enc;
    if (diag && diag->device) {
        if (!diag->host || diag->host->size() / 128 <= ch) return false;
        device = diag->device + ch * 128;
        if (fast_enc) full_history = aif25_needs_full_history(diag->host->data() + ch * 128);
    }
    return true;
}

struct aif25_chunk_dispatch {
    const float * device = nullptr;
    bool full_history = false;
    bool use_edges = true;
};

// Keep predecoded edge-table lookup decoupled from full_history so negative-diagonal chunks retain
// predecoded edges when fast_enc is enabled and decode on the fly only when disabled.
static inline bool aif25_select_chunk_dispatch(
        const ai4_v3_tile_diag & base, const ai4_v3_tile_diag & sub16, int sbw, size_t ch,
        bool fast_enc, aif25_chunk_dispatch & out,
        const ai4_v3_tile_diag * sub8 = nullptr) {
    out = aif25_chunk_dispatch{};
    if (!aif25_chunk_diagonal(base, sub16, sbw, ch, out.device, out.full_history, fast_enc, sub8)) {
        return false;
    }
    out.use_edges = fast_enc;
    return true;
}

#ifdef __CUDACC__
#define AIF25_INLINE __host__ __device__ __forceinline__
#else
#define AIF25_INLINE inline
#endif

static AIF25_INLINE int aif25_pad(int idx) { return idx + (idx >> 5); }

static AIF25_INLINE bool aif25_can_prune(bool full, int start, int step) {
    return !full && start >= 0 && step < 2;
}

// A negative cost can revive a 1e30f survivor. Its history need not overlap the destination bits.
static AIF25_INLINE void aif25_save_full_history(
        uint16_t * next, const uint16_t * cur, int m, int t, int lo, bool won) {
    const int state = won ? (t << 5) | lo : 0;
    const int pred = state & 2047;
    for (int k = 0; k < m; ++k) {
        next[2112 * k + aif25_pad(t)] = cur[2112 * k + aif25_pad(pred)];
    }
    next[2112 * m + aif25_pad(t)] = (uint16_t) state;
}

// With nonnegative costs a no-winner state cannot recover. Its prefix comes from predecessor zero.
static AIF25_INLINE uint16_t aif25_compact_history(const uint16_t * cur, int m, int lo, uint32_t prefix, bool won) {
    if (!won) return m ? cur[0] >> 5 : 0;
    return (uint16_t) ((lo << 10) | (prefix >> 5));
}

template <bool FULL>
static AIF25_INLINE uint32_t aif25_history_state(
        const uint16_t * cur, int pred, uint32_t suffix, int m, int k) {
    if (FULL) return cur[2112 * k + aif25_pad(pred)];
    // Three overlapping 16-bit states need only three 5-bit suffixes in addition to pred.
    const uint32_t path = ((uint32_t) pred << 15) | suffix;
    return (path >> (5 * (3 - m + k))) & 65535u;
}

#undef AIF25_INLINE
