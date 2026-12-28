#pragma once

// TREE1SEQ (N5): marks a FLASH_ATTN_EXT node whose KQ mask is arbitrary (e.g. a tree ancestor mask where a key
// at an earlier or equal position can be masked). Backends must honor the mask element-wise and decline causal
// or prefix-only shortcuts (I64 prefix masks, scan_mask/KV_max truncation, INKKV/INKREL relative-position paths).
// Default 0 on chain/prefill/decode nodes keeps the default path bit-identical.
// Slot: bit 30 of op_params[13] (non-overlapping with GGML_INK_SJ_D128_MAGIC = 0x494b44 in bits 0..23 and the
// LLAMA_INKKV_KUNROT bit 29, ggml-inksj.h).
// Bit 28 of op_params[13] (non-SJ-KVaRN nodes only, src[6] == NULL): marks a sparse FLASH_ATTN_EXT node whose
// query rows within each stream belong strictly to the same sequence with contiguous positions and a plain
// 0/-inf causal mask (used by opt-in GGML_CUDA_UNION_SFA=1).
// Header-only so that ggml.h stays untouched.

#include "ggml.h"

#define GGML_FA_MASK_ARBITRARY_PARAM    13
#define GGML_FA_MASK_ARBITRARY_BIT      0x40000000
#define GGML_FA_UNION_CONTIG_SEQ_PARAM  13
#define GGML_FA_UNION_CONTIG_SEQ_BIT    0x10000000

static inline bool ggml_flash_attn_ext_is_mask_arbitrary(const struct ggml_tensor * a) {
    return a != NULL && a->op == GGML_OP_FLASH_ATTN_EXT &&
           (a->op_params[GGML_FA_MASK_ARBITRARY_PARAM] & GGML_FA_MASK_ARBITRARY_BIT) != 0;
}

static inline void ggml_flash_attn_ext_set_mask_arbitrary(struct ggml_tensor * a) {
    GGML_ASSERT(a != NULL && a->op == GGML_OP_FLASH_ATTN_EXT);
    a->op_params[GGML_FA_MASK_ARBITRARY_PARAM] |= GGML_FA_MASK_ARBITRARY_BIT;
}

static inline bool ggml_flash_attn_ext_is_union_contig_seq(const struct ggml_tensor * a) {
    return a != NULL && a->op == GGML_OP_FLASH_ATTN_EXT && a->src[6] == NULL &&
           (a->op_params[GGML_FA_UNION_CONTIG_SEQ_PARAM] & GGML_FA_UNION_CONTIG_SEQ_BIT) != 0;
}

static inline void ggml_flash_attn_ext_set_union_contig_seq(struct ggml_tensor * a) {
    GGML_ASSERT(a != NULL && a->op == GGML_OP_FLASH_ATTN_EXT && a->src[6] == NULL);
    a->op_params[GGML_FA_UNION_CONTIG_SEQ_PARAM] |= GGML_FA_UNION_CONTIG_SEQ_BIT;
}

// The F16 KQ mask of a cache for a sliding window: most of its cells may be hidden from every row (a ring of window plus ubatch). Decode kernels
// then look for the tiles with visible cells first and share out only those. A hint: without it, or ignored, the result is the same.
#define GGML_KQ_MASK_WINDOW_PARAM  3
#define GGML_KQ_MASK_WINDOW_MAGIC  0x574e4457

static inline void ggml_kq_mask_set_window(struct ggml_tensor * mask, int32_t n_window) {
    mask->op_params[GGML_KQ_MASK_WINDOW_PARAM]     = GGML_KQ_MASK_WINDOW_MAGIC;
    mask->op_params[GGML_KQ_MASK_WINDOW_PARAM + 1] = n_window;
}

// The cache cell of the mask's first column (its K and V views start there too); 0 unless set
static inline void ggml_kq_mask_set_first(struct ggml_tensor * mask, int32_t first) {
    mask->op_params[GGML_KQ_MASK_WINDOW_PARAM + 2] = first;
}

static inline int32_t ggml_kq_mask_first(const struct ggml_tensor * mask) {
    return mask->op_params[GGML_KQ_MASK_WINDOW_PARAM + 2];
}

// cells of the window, 0: not such a mask
static inline int32_t ggml_kq_mask_window(const struct ggml_tensor * mask) {
    if (mask != NULL && mask->view_src != NULL) {
        mask = mask->view_src;
    }
    return mask != NULL && mask->op == GGML_OP_NONE && mask->type == GGML_TYPE_F16 &&
        mask->op_params[GGML_KQ_MASK_WINDOW_PARAM] == GGML_KQ_MASK_WINDOW_MAGIC ? mask->op_params[GGML_KQ_MASK_WINDOW_PARAM + 1] : 0;
}
