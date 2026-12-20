#pragma once

// Opt-in GPU-side causal and sliding-window attention mask generation
// (LLAMA_NANO_GPU_MASK=1 / GGML_CUDA_GPU_MASK=1, default OFF).
//
// Shared host/device POD descriptors, exact visibility rules, env parsing,
// and bit-exact F16/F32 reference fills for CPU and CUDA.

#include <stdint.h>

#ifdef __cplusplus
#include <algorithm>
#include <cstdlib>
#include <cstring>
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#    define GGML_GPU_MASK_HD __host__ __device__ __forceinline__
#else
#    define GGML_GPU_MASK_HD static inline
#endif

// Matches llama_swa_type values (verified by static_assert in llama-kv-cache.cpp).
enum ggml_gpu_mask_swa_type {
    GGML_GPU_MASK_SWA_NONE      = 0,
    GGML_GPU_MASK_SWA_STANDARD  = 1,
    GGML_GPU_MASK_SWA_CHUNKED   = 2,
    GGML_GPU_MASK_SWA_SYMMETRIC = 3,
};

// Per-row visibility intervals over columns j in [0, n_kv):
//   cell j is visible (0.0) iff:
//     (j < sink_end) || (j >= win_beg && j < win_end)
//   otherwise masked (-INFINITY).
// Covers causal prefix, non-causal prefix, and standard/chunked/symmetric SWA
// with optional attention sinks [0, sink_end) in one uniform 12-byte descriptor.
struct ggml_gpu_mask_row {
    int32_t sink_end;
    int32_t win_beg;
    int32_t win_end;
};

// Small scalar/device-counter descriptor for graph-capture-safe GPU mask generation.
// Suitable for resident device memory updated by a tiny scalar write or device counter
// between decode/MTP rounds with zero host synchronization or graph recapture.
struct ggml_gpu_mask_counter {
    int32_t n_past;      // number of KV cells prior to query token 0 (contiguous positions 0..n_past-1)
    int32_t n_tokens;    // active query rows T (1..n_rows); rows >= n_tokens are all -INF
    int32_t n_swa;       // sliding window width (>0 when swa_type != NONE)
    int32_t swa_type;    // ggml_gpu_mask_swa_type
    int32_t n_swa_sink;  // number of sink positions [0, n_swa_sink) kept visible under SWA
    int32_t causal;      // 1 = causal (p0 <= p1), 0 = non-causal
    int32_t n_kv_used;   // total populated KV cells (<= 0 means n_past + n_tokens)
    int32_t reserved;    // 0
};

#define GGML_GPU_MASK_INLINE_MAX_ROWS 32
#define GGML_GPU_MASK_MAX_ROWS        65535

// Exact IEEE-754 binary16 / binary32 bit patterns for 0.0 and -INFINITY.
#define GGML_GPU_MASK_F16_KEEP 0x0000u
#define GGML_GPU_MASK_F16_DROP 0xFC00u
#define GGML_GPU_MASK_F32_KEEP 0x00000000u
#define GGML_GPU_MASK_F32_DROP 0xFF800000u

#ifdef __cplusplus

// Strict env parser: LLAMA_NANO_GPU_MASK takes precedence when set and non-empty;
// otherwise falls back to GGML_CUDA_GPU_MASK. Enabled iff exact string "1".
static inline bool ggml_gpu_mask_parse_env_str(const char * nano_env, const char * cuda_env) {
    if (nano_env != nullptr && nano_env[0] != '\0') {
        return std::strcmp(nano_env, "1") == 0;
    }
    if (cuda_env != nullptr && cuda_env[0] != '\0') {
        return std::strcmp(cuda_env, "1") == 0;
    }
    return false;
}

static inline bool ggml_gpu_mask_enabled() {
    static const bool on = ggml_gpu_mask_parse_env_str(
            std::getenv("LLAMA_NANO_GPU_MASK"),
            std::getenv("GGML_CUDA_GPU_MASK"));
    return on;
}

static inline bool ggml_gpu_mask_check_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_NANO_GPU_MASK_CHECK");
        return e != nullptr && std::strcmp(e, "1") == 0;
    }();
    return on;
}

GGML_GPU_MASK_HD int64_t ggml_gpu_mask_clamp64(int64_t v, int64_t lo, int64_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

// Clamp and canonicalize a row interval against n_kv.
// If the sink prefix touches or overlaps the window [win_beg, win_end), merge them
// into one interval [0, max(sink_end, win_end)) so vectorized bulk fills hit the fast path.
GGML_GPU_MASK_HD ggml_gpu_mask_row ggml_gpu_mask_normalize_row(ggml_gpu_mask_row r, int64_t n_kv) {
    int64_t s = ggml_gpu_mask_clamp64((int64_t) r.sink_end, 0, n_kv);
    int64_t b = ggml_gpu_mask_clamp64((int64_t) r.win_beg,  0, n_kv);
    int64_t e = ggml_gpu_mask_clamp64((int64_t) r.win_end,  0, n_kv);
    if (e <= b) {
        // Window is empty; keep only [0, s) as the single interval [0, s).
        b = 0;
        e = s;
        s = 0;
    } else if (s > 0 && b <= s) {
        // Sink [0, s) touches or overlaps [b, e) -> merge into [0, max(s, e)).
        e = s > e ? s : e;
        b = 0;
        s = 0;
    }
    ggml_gpu_mask_row out;
    out.sink_end = (int32_t) s;
    out.win_beg  = (int32_t) b;
    out.win_end  = (int32_t) e;
    return out;
}

GGML_GPU_MASK_HD bool ggml_gpu_mask_cell_visible(ggml_gpu_mask_row r, int64_t j) {
    return (j < (int64_t) r.sink_end) || (j >= (int64_t) r.win_beg && j < (int64_t) r.win_end);
}

// Compute exact visibility intervals for row `row` directly from a scalar/device counter
// (contiguous KV positions p0 == j for j in [0, n_prefix), query position p1 = n_past + row).
GGML_GPU_MASK_HD ggml_gpu_mask_row ggml_gpu_mask_counter_to_row(
        const ggml_gpu_mask_counter & ctr, int64_t row, int64_t n_kv) {
    ggml_gpu_mask_row empty = { 0, 0, 0 };
    if (n_kv <= 0 || row < 0 || row >= (int64_t) ctr.n_tokens || ctr.n_past < 0) {
        return empty;
    }
    const int64_t raw_used = ctr.n_kv_used > 0
            ? (int64_t) ctr.n_kv_used
            : (int64_t) ctr.n_past + (int64_t) ctr.n_tokens;
    const int64_t n_prefix = ggml_gpu_mask_clamp64(raw_used, 0, n_kv);
    const int64_t p1       = (int64_t) ctr.n_past + row;
    const int64_t hi_c     = ctr.causal != 0
            ? ggml_gpu_mask_clamp64(p1 + 1, 0, n_prefix)
            : n_prefix;

    int64_t sink_end = 0;
    int64_t win_beg  = 0;
    int64_t win_end  = hi_c;

    if (ctr.swa_type != GGML_GPU_MASK_SWA_NONE && ctr.n_swa > 0) {
        const int64_t n_swa = (int64_t) ctr.n_swa;
        const int64_t sink  = ctr.n_swa_sink > 0 ? (int64_t) ctr.n_swa_sink : 0;
        sink_end = ggml_gpu_mask_clamp64(sink, 0, hi_c);
        if (ctr.swa_type == GGML_GPU_MASK_SWA_STANDARD) {
            win_beg = ggml_gpu_mask_clamp64(p1 - n_swa + 1, 0, hi_c);
            win_end = hi_c;
        } else if (ctr.swa_type == GGML_GPU_MASK_SWA_CHUNKED) {
            win_beg = ggml_gpu_mask_clamp64((p1 / n_swa) * n_swa, 0, hi_c);
            win_end = hi_c;
        } else if (ctr.swa_type == GGML_GPU_MASK_SWA_SYMMETRIC) {
            const int64_t half = n_swa / 2;
            win_beg = ggml_gpu_mask_clamp64(p1 - half, 0, hi_c);
            win_end = ggml_gpu_mask_clamp64(p1 + half + 1, 0, hi_c);
        }
    }

    ggml_gpu_mask_row r;
    r.sink_end = (int32_t) sink_end;
    r.win_beg  = (int32_t) win_beg;
    r.win_end  = (int32_t) win_end;
    return ggml_gpu_mask_normalize_row(r, n_kv);
}

#ifndef __CUDA_ARCH__
// Host helper: compute exact visibility intervals over an ascending non-negative
// position array pos[0..n_prefix-1] (O(log n_prefix) binary searches, zero linear scan).
static inline bool ggml_gpu_mask_row_from_pos(
        const int32_t * pos,
        int64_t n_prefix,
        int64_t n_kv,
        int32_t p1,
        bool causal,
        uint32_t n_swa,
        int32_t swa_type,
        uint32_t n_swa_sink,
        ggml_gpu_mask_row & out) {
    if (n_kv <= 0 || n_prefix < 0 || n_prefix > n_kv || p1 < 0) {
        return false;
    }
    if (swa_type != GGML_GPU_MASK_SWA_NONE && n_swa == 0) {
        return false;
    }
    const int64_t hi_c = causal
            ? (int64_t) (std::upper_bound(pos, pos + n_prefix, p1) - pos)
            : n_prefix;

    int64_t sink_end = 0;
    int64_t win_beg  = 0;
    int64_t win_end  = hi_c;

    if (swa_type != GGML_GPU_MASK_SWA_NONE) {
        if (n_swa_sink > 0) {
            sink_end = n_swa_sink >= (uint32_t) INT32_MAX
                    ? hi_c
                    : (int64_t) (std::lower_bound(pos, pos + hi_c, (int32_t) n_swa_sink) - pos);
        }
        if (swa_type == GGML_GPU_MASK_SWA_STANDARD) {
            const int64_t p_lo = (int64_t) p1 - (int64_t) n_swa + 1;
            win_beg = p_lo <= 0 ? 0 : (int64_t) (std::lower_bound(pos, pos + hi_c, (int32_t) p_lo) - pos);
            win_end = hi_c;
        } else if (swa_type == GGML_GPU_MASK_SWA_CHUNKED) {
            const int32_t p_lo = (int32_t) (((int64_t) p1 / (int64_t) n_swa) * (int64_t) n_swa);
            win_beg = p_lo <= 0 ? 0 : (int64_t) (std::lower_bound(pos, pos + hi_c, p_lo) - pos);
            win_end = hi_c;
        } else if (swa_type == GGML_GPU_MASK_SWA_SYMMETRIC) {
            const int64_t half = (int64_t) (n_swa / 2);
            const int64_t p_lo = (int64_t) p1 - half;
            const int64_t p_hi = (int64_t) p1 + half;
            win_beg = p_lo <= 0 ? 0 : (int64_t) (std::lower_bound(pos, pos + hi_c, (int32_t) p_lo) - pos);
            win_end = p_hi > INT32_MAX ? hi_c : (int64_t) (std::upper_bound(pos, pos + hi_c, (int32_t) p_hi) - pos);
        } else {
            return false;
        }
    }

    ggml_gpu_mask_row r;
    r.sink_end = (int32_t) sink_end;
    r.win_beg  = (int32_t) win_beg;
    r.win_end  = (int32_t) win_end;
    out = ggml_gpu_mask_normalize_row(r, n_kv);
    return true;
}

// Host bit-exact fill from row intervals (used for fallback materialization and tests).
static inline void ggml_gpu_mask_fill_host_f16(
        uint16_t * dst, const ggml_gpu_mask_row * rows, int64_t n_rows, int64_t n_kv) {
    constexpr uint16_t keep = (uint16_t) GGML_GPU_MASK_F16_KEEP;
    constexpr uint16_t drop = (uint16_t) GGML_GPU_MASK_F16_DROP;
    for (int64_t r = 0; r < n_rows; ++r) {
        const ggml_gpu_mask_row row = ggml_gpu_mask_normalize_row(rows[r], n_kv);
        uint16_t * out = dst + (size_t) r * (size_t) n_kv;
        std::fill(out, out + n_kv, drop);
        if (row.sink_end > 0) {
            std::fill(out, out + row.sink_end, keep);
        }
        if (row.win_end > row.win_beg) {
            std::fill(out + row.win_beg, out + row.win_end, keep);
        }
    }
}

static inline void ggml_gpu_mask_fill_host_f32(
        uint32_t * dst, const ggml_gpu_mask_row * rows, int64_t n_rows, int64_t n_kv) {
    constexpr uint32_t keep = GGML_GPU_MASK_F32_KEEP;
    constexpr uint32_t drop = GGML_GPU_MASK_F32_DROP;
    for (int64_t r = 0; r < n_rows; ++r) {
        const ggml_gpu_mask_row row = ggml_gpu_mask_normalize_row(rows[r], n_kv);
        uint32_t * out = dst + (size_t) r * (size_t) n_kv;
        std::fill(out, out + n_kv, drop);
        if (row.sink_end > 0) {
            std::fill(out, out + row.sink_end, keep);
        }
        if (row.win_end > row.win_beg) {
            std::fill(out + row.win_beg, out + row.win_end, keep);
        }
    }
}
#endif // !__CUDA_ARCH__

#endif // __cplusplus
