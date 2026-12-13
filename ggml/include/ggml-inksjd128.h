#pragma once

// INKPREFILL (fork): marks an SJ-KVaRN FLASH_ATTN_EXT node whose 256-wide heads are two packed 128-wide heads, as
// build_attn_rel_sj (src/llama-graph.cpp) builds them for Inkling 2: KV head 2i in lanes [0, 128) and 2i+1 in
// [128, 256) of cache head i; q head 2g*i + c holds [q, 0] for c < g and [0, q] for c >= g (g = q heads per 128-wide
// KV head), and only that half of each output row is read. A backend may then run the two real D 128 heads and leave the
// other half of each output row zero (CUDA: ggml-cuda/inksjd128.cu). Other backends ignore the flag.
// Header-only so that ggml.h stays untouched.

#include "ggml.h"

#define GGML_INK_SJ_D128_PARAM 13
#define GGML_INK_SJ_D128_MAGIC 0x494b44
#define GGML_INK_SJ_D128_MASK  0x00ffffff // bits 0..23; bit 29 = KUNROT (ggml-inksj.h), bit 30 = TREE1SEQ (ggml-fa-mask.h)
// bit 28: K is stored un-rotated (LLAMA_INKKV_KUNROT) on an unfused-rotation node (GGML_SJKVARN_FUSED_ROT off, the ggml
// build default): the graph skipped the Q WHT and still un-rotates the output. Fused KUNROT nodes carry the KUNROT bit
// instead. Read only by the CUDA D128 path; the generic routes need no flag on unfused nodes (Q and K share the plain basis).
#define GGML_INK_SJ_D128_KPLAIN_BIT 0x10000000
// bit 27 (SJKV128, build_attn head pairs on any GQA model): the cache rotates each 128-wide half on its own (128-point
// block transform, ggml_turbo_wht group 128) on an unfused-rotation node, so Q, K and V already share one basis per
// half: the D128 path rotates nothing (no Q rotate-back, K and V stored as read, output written as computed) and the
// graph un-rotates the output with group 128.
#define GGML_INK_SJ_D128_BASIS128_BIT 0x08000000

static inline bool ggml_flash_attn_ext_is_ink_sj_d128(const struct ggml_tensor * a) {
    return a->op == GGML_OP_FLASH_ATTN_EXT && (a->op_params[GGML_INK_SJ_D128_PARAM] & GGML_INK_SJ_D128_MASK) == GGML_INK_SJ_D128_MAGIC;
}

static inline bool ggml_flash_attn_ext_is_ink_sj_d128_kplain(const struct ggml_tensor * a) {
    return ggml_flash_attn_ext_is_ink_sj_d128(a) && (a->op_params[GGML_INK_SJ_D128_PARAM] & GGML_INK_SJ_D128_KPLAIN_BIT) != 0;
}

static inline void ggml_flash_attn_ext_set_ink_sj_d128_kplain(struct ggml_tensor * a) {
    GGML_ASSERT(ggml_flash_attn_ext_is_ink_sj_d128(a));
    a->op_params[GGML_INK_SJ_D128_PARAM] |= GGML_INK_SJ_D128_KPLAIN_BIT;
}

static inline bool ggml_flash_attn_ext_is_ink_sj_d128_basis128(const struct ggml_tensor * a) {
    return ggml_flash_attn_ext_is_ink_sj_d128(a) && (a->op_params[GGML_INK_SJ_D128_PARAM] & GGML_INK_SJ_D128_BASIS128_BIT) != 0;
}

static inline void ggml_flash_attn_ext_set_ink_sj_d128_basis128(struct ggml_tensor * a) {
    GGML_ASSERT(ggml_flash_attn_ext_is_ink_sj_d128(a));
    a->op_params[GGML_INK_SJ_D128_PARAM] |= GGML_INK_SJ_D128_BASIS128_BIT;
}

static inline void ggml_flash_attn_ext_set_ink_sj_d128(struct ggml_tensor * a) {
    GGML_ASSERT(a->op == GGML_OP_FLASH_ATTN_EXT && a->src[6] != NULL && (a->op_params[GGML_INK_SJ_D128_PARAM] & GGML_INK_SJ_D128_MASK) == 0);
    a->op_params[GGML_INK_SJ_D128_PARAM] |= GGML_INK_SJ_D128_MAGIC;
}
