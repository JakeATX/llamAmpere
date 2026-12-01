#pragma once

// TREE1SEQ (N5): marks a FLASH_ATTN_EXT node whose KQ mask is arbitrary (e.g. a tree ancestor mask where a key
// at an earlier or equal position can be masked). Backends must honor the mask element-wise and decline causal
// or prefix-only shortcuts (I64 prefix masks, scan_mask/KV_max truncation, INKKV/INKREL relative-position paths).
// Default 0 on chain/prefill/decode nodes keeps the default path bit-identical.
// Slot: bit 30 of op_params[13] (non-overlapping with GGML_INK_SJ_D128_MAGIC = 0x494b44 in bits 0..23 and the
// LLAMA_INKKV_KUNROT bit 29, ggml-inksj.h).
// Header-only so that ggml.h stays untouched.

#include "ggml.h"

#define GGML_FA_MASK_ARBITRARY_PARAM 13
#define GGML_FA_MASK_ARBITRARY_BIT   0x40000000

static inline bool ggml_flash_attn_ext_is_mask_arbitrary(const struct ggml_tensor * a) {
    return a != NULL && a->op == GGML_OP_FLASH_ATTN_EXT &&
           (a->op_params[GGML_FA_MASK_ARBITRARY_PARAM] & GGML_FA_MASK_ARBITRARY_BIT) != 0;
}

static inline void ggml_flash_attn_ext_set_mask_arbitrary(struct ggml_tensor * a) {
    GGML_ASSERT(a != NULL && a->op == GGML_OP_FLASH_ATTN_EXT);
    a->op_params[GGML_FA_MASK_ARBITRARY_PARAM] |= GGML_FA_MASK_ARBITRARY_BIT;
}
