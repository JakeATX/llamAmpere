#pragma once

// Position-compare KQ mask (LLAMA_KQ_POSMASK, default OFF).
//
// Instead of a host-built [n_kv, n_rows] mask, the host uploads one compact I32 descriptor:
//   kv_pos[n_groups][n_kv]  position of each cell for the group's sequence, -1 if the cell is empty or not in it
//   rows[n_rows]            ggml_pos_mask_qrow (query position, group, 64-bit keep window)
// i.e. n_kv + 4*n_rows ints for a single-sequence ubatch, and the backend expands it into the F16/F32 mask or the
// [#175] one-bit packed I32 mask. The visibility rule below is the host loop's (llama-kv-cache.cpp
// set_input_attn_mask_impl without ALiBi and M-RoPE), so both sides produce the same bits.

#include <stdint.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#    define GGML_POS_MASK_HD __host__ __device__ __forceinline__
#else
#    define GGML_POS_MASK_HD static inline
#endif

// SWA type values match llama_swa_type and ggml_gpu_mask_swa_type
#define GGML_POS_MASK_SWA_NONE      0
#define GGML_POS_MASK_SWA_STANDARD  1
#define GGML_POS_MASK_SWA_CHUNKED   2
#define GGML_POS_MASK_SWA_SYMMETRIC 3

#define GGML_POS_MASK_MAX_GROUPS 8
#define GGML_POS_MASK_MAX_ROWS   65535

struct ggml_pos_mask_params {
    int32_t n_kv;       // mask columns (cells) per row
    int32_t n_rows;     // query rows
    int32_t n_groups;   // kv_pos rows in the descriptor (one per distinct sequence)
    int32_t causal;     // 1: hide cells with p0 > p1
    int32_t n_swa;
    int32_t swa_type;
    int32_t n_swa_sink; // cells with p0 < n_swa_sink are exempt from the window
    int32_t tail_c0;    // first cell of the per-row 64-cell keep window, -1 = no window
};

struct ggml_pos_mask_qrow {
    int32_t  q_pos;
    int32_t  group;
    uint32_t keep_lo;   // bit b: cell tail_c0 + b may be visible (b < 32)
    uint32_t keep_hi;   // bit b: cell tail_c0 + 32 + b may be visible
};

static_assert(sizeof(ggml_pos_mask_qrow) == 4*sizeof(int32_t), "ggml_pos_mask_qrow must be 4 ints");

GGML_POS_MASK_HD int64_t ggml_pos_mask_desc_ints(const ggml_pos_mask_params & p) {
    return (int64_t) p.n_groups*p.n_kv + 4*(int64_t) p.n_rows;
}

GGML_POS_MASK_HD bool ggml_pos_mask_visible(const ggml_pos_mask_params & p, int32_t p0, const ggml_pos_mask_qrow & q, int64_t j) {
    if (p0 < 0) {
        return false;
    }
    const int32_t p1 = q.q_pos;
    if (p.causal && p0 > p1) {
        return false;
    }
    if (p.swa_type != GGML_POS_MASK_SWA_NONE && p0 >= p.n_swa_sink) {
        if (p.swa_type == GGML_POS_MASK_SWA_STANDARD) {
            if (p1 - p0 >= p.n_swa) {
                return false;
            }
        } else if (p.swa_type == GGML_POS_MASK_SWA_CHUNKED) {
            if (p0 < (p1 / p.n_swa) * p.n_swa) {
                return false;
            }
        } else if (p.swa_type == GGML_POS_MASK_SWA_SYMMETRIC) {
            const int32_t half = p.n_swa / 2;
            const int32_t d    = p1 - p0;
            if (d < -half || d > half) {
                return false;
            }
        }
    }
    if (p.tail_c0 >= 0) {
        const int64_t r = j - p.tail_c0;
        if (r >= 0 && r < 64) {
            const uint32_t w = r < 32 ? q.keep_lo : q.keep_hi;
            if (((w >> (r & 31)) & 1u) == 0) {
                return false;
            }
        }
    }
    return true;
}

#ifdef __cplusplus
#include <cstdlib>

// LLAMA_KQ_POSMASK: unset/0 = off, 1 = on where the descriptor is smaller than the mask, 2 = on for every eligible mask
static inline int ggml_pos_mask_mode() {
    static const int mode = [] {
        const char * e = std::getenv("LLAMA_KQ_POSMASK");
        return e ? std::atoi(e) : 0;
    }();
    return mode;
}

#ifndef __CUDA_ARCH__
// Host expansion (fallback when the backend fill is not taken, and the reference for tests).
// F16/F32 rows hold n_kv values; packed rows hold n_w = (n_kv + 31)/32 words, bits past n_kv stay 0.
static inline void ggml_pos_mask_fill_host(const ggml_pos_mask_params & p, const int32_t * desc, void * dst, int elem_bytes, bool packed) {
    const int32_t * kv_pos = desc;
    const ggml_pos_mask_qrow * rows = (const ggml_pos_mask_qrow *) (desc + (int64_t) p.n_groups*p.n_kv);
    const int64_t n_w = ((int64_t) p.n_kv + 31)/32;
    for (int64_t i = 0; i < p.n_rows; ++i) {
        const ggml_pos_mask_qrow q = rows[i];
        const int32_t * kp = kv_pos + (int64_t) q.group*p.n_kv;
        if (packed) {
            uint32_t * row = (uint32_t *) dst + i*n_w;
            for (int64_t w = 0; w < n_w; ++w) {
                uint32_t bits = 0;
                for (int64_t b = 0; b < 32 && 32*w + b < p.n_kv; ++b) {
                    bits |= uint32_t(ggml_pos_mask_visible(p, kp[32*w + b], q, 32*w + b)) << b;
                }
                row[w] = bits;
            }
        } else if (elem_bytes == 2) {
            uint16_t * row = (uint16_t *) dst + i*p.n_kv;
            for (int64_t j = 0; j < p.n_kv; ++j) {
                row[j] = ggml_pos_mask_visible(p, kp[j], q, j) ? 0x0000u : 0xFC00u;
            }
        } else {
            uint32_t * row = (uint32_t *) dst + i*p.n_kv;
            for (int64_t j = 0; j < p.n_kv; ++j) {
                row[j] = ggml_pos_mask_visible(p, kp[j], q, j) ? 0x00000000u : 0xFF800000u;
            }
        }
    }
}
#endif // __CUDA_ARCH__
#endif // __cplusplus
