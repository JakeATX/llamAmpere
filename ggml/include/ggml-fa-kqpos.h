#pragma once

// Header-only so that ggml.h stays untouched.
#include "ggml.h"

// KQPOS (mask-free attention, LLAMA_KQ_MASKFREE): the mask input of a node is not a [n_kv, n_rows] table but the
// position descriptor of ggml-pos-mask.h behind a header of GGML_KQPOS_HDR ints (struct ggml_pos_mask_params):
//   I32 [GGML_KQPOS_HDR + n_groups*n_kv + 4*n_rows], allocated for the largest group count of the context.
// Backends test each (row, cell) with ggml_pos_mask_visible, so the visible set is the dense mask's. The graph marks
// the input with op_params[1] = GGML_KQPOS_MAGIC (op_params[0] = n_kv); ggml_flash_attn_ext then sets bit 26 of
// op_params[13] on the node, which is what backends test (device copies of an input do not keep its op_params).
// Non-SJ-KVaRN nodes only (src[6] == NULL): on SJ nodes the slot holds the D128 magic, bit 27 (BASIS128) and stream counts.
// Width and rows of the visibility table: K->ne[1] cells by Q->ne[1] rows. No views of the input are allowed.
#define GGML_KQPOS_MAGIC     0x4b51504f
#define GGML_KQPOS_HDR       8
#define GGML_FA_KQPOS_PARAM  13
#define GGML_FA_KQPOS_BIT    0x04000000

static inline bool ggml_kqpos_input_is(const struct ggml_tensor * m) {
    return m != NULL && m->type == GGML_TYPE_I32 && m->op == GGML_OP_NONE && m->view_src == NULL &&
           m->op_params[1] == GGML_KQPOS_MAGIC;
}

static inline bool ggml_flash_attn_ext_is_kqpos(const struct ggml_tensor * a) {
    return a != NULL && a->op == GGML_OP_FLASH_ATTN_EXT && a->src[3] != NULL && a->src[6] == NULL &&
           (a->op_params[GGML_FA_KQPOS_PARAM] & GGML_FA_KQPOS_BIT) != 0;
}

static inline void ggml_flash_attn_ext_clear_kqpos(struct ggml_tensor * a) {
    a->op_params[GGML_FA_KQPOS_PARAM] &= ~GGML_FA_KQPOS_BIT;
}

// ints of a KQPOS input for n_kv cells, n_rows query rows and up to n_groups sequences
static inline int64_t ggml_kqpos_ints(int64_t n_kv, int64_t n_rows, int64_t n_groups) {
    return GGML_KQPOS_HDR + n_groups*n_kv + 4*n_rows;
}
