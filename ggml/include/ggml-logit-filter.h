#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Batched single-sync GPU logit filter ABI shared between llama_context and ggml-cuda.
// Filters up to GGML_BLF_MAX_ROWS output rows directly on GPU logits in one batched pass
// and transfers one compact packed D2H buffer (~4-16 KiB for 8 verify rows) into pinned
// host memory with a single host synchronization.

#define GGML_BLF_MAX_ROWS 32
#define GGML_BLF_MAX_KEEP 256
#define GGML_BLF_CAP_SMALL 64
#define GGML_BLF_MAX_BANS 64

enum ggml_blf_mode {
    GGML_BLF_MODE_NONE  = 0,
    GGML_BLF_MODE_TOP_K = 1, // leading [bans,] top_k (1 <= top_k <= 256)
    GGML_BLF_MODE_MIN_P = 2, // leading [bans,] min_p (0 < min_p <= 1, min_keep <= 1)
    GGML_BLF_MODE_TOP_P = 3, // leading [bans,] top_p (0 < top_p < 1, min_keep <= 256)
};

enum ggml_blf_flags {
    GGML_BLF_FLAG_SORTED_DESC = 1u << 0,
    GGML_BLF_FLAG_TOP_K_DONE  = 1u << 1,
    GGML_BLF_FLAG_MIN_P_DONE  = 1u << 2,
    GGML_BLF_FLAG_TOP_P_DONE  = 1u << 3,
    GGML_BLF_FLAG_FALLBACK    = 1u << 4,
};

struct ggml_blf_row_req {
    int32_t  src_row;   // row index in t_logits [0 .. n_outputs-1]
    uint32_t mode;      // ggml_blf_mode
    int32_t  top_k;     // MODE_TOP_K: 1..256
    int32_t  min_keep;  // >= 1
    float    top_p;     // MODE_TOP_P: (0, 1)
    float    min_p;     // MODE_MIN_P: (0, 1]
    int32_t  ban_off;   // offset into ggml_blf_batch_params::bans
    int32_t  ban_cnt;   // number of -INF banned token IDs for this row
};

// Passed by value to CUDA kernels (fits in constant parameter bank: ~1.3 KiB, zero H2D copy).
struct ggml_blf_batch_params {
    int32_t                 n_rows;
    int32_t                 out_cap; // GGML_BLF_CAP_SMALL (64) or GGML_BLF_MAX_KEEP (256)
    int32_t                 n_bans;
    int32_t                 _pad;
    struct ggml_blf_row_req rows[GGML_BLF_MAX_ROWS];
    int32_t                 bans[GGML_BLF_MAX_BANS];
};

// Packed per-row output layout in device & pinned host buffers:
//   [0 .. 15]                 : ggml_blf_row_hdr (16 B)
//   [16 .. 16 + 4*cap - 1]    : int32_t ids[cap]
//   [16 + 4*cap .. 16 + 8*cap]: float   logits[cap]
struct ggml_blf_row_hdr {
    int32_t  count;     // [1..cap] surviving candidates, or -1 = fallback to CPU single-row
    uint32_t flags;     // ggml_blf_flags
    float    max_logit; // exact max non-banned logit for diagnostics
    int32_t  cap;       // out_cap used to pack this row
};

static inline size_t ggml_blf_row_bytes(int32_t cap) {
    return sizeof(struct ggml_blf_row_hdr) + (size_t) cap * (sizeof(int32_t) + sizeof(float));
}

static inline const struct ggml_blf_row_hdr * ggml_blf_row_hdr_const(const void * base, int32_t r, int32_t cap) {
    return (const struct ggml_blf_row_hdr *) ((const uint8_t *) base + (size_t) r * ggml_blf_row_bytes(cap));
}

static inline struct ggml_blf_row_hdr * ggml_blf_row_hdr_mut(void * base, int32_t r, int32_t cap) {
    return (struct ggml_blf_row_hdr *) ((uint8_t *) base + (size_t) r * ggml_blf_row_bytes(cap));
}

static inline const int32_t * ggml_blf_row_ids_const(const void * base, int32_t r, int32_t cap) {
    return (const int32_t *) ((const uint8_t *) base + (size_t) r * ggml_blf_row_bytes(cap) + sizeof(struct ggml_blf_row_hdr));
}

static inline const float * ggml_blf_row_logits_const(const void * base, int32_t r, int32_t cap) {
    return (const float *) ((const uint8_t *) base + (size_t) r * ggml_blf_row_bytes(cap) + sizeof(struct ggml_blf_row_hdr) + (size_t) cap * sizeof(int32_t));
}

#ifdef __cplusplus
}
#endif
