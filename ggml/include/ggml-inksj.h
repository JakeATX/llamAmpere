#pragma once

// INKKV (fork): Inkling 2 attention on the SJ-KVaRN 4/4 cache, 128-wide heads packed in pairs.
//
// A node marked with ggml_flash_attn_ext_set_inksj is an SJ-KVaRN FA node (src[6] set, D 256) whose 256-wide cache
// head i holds the 128-wide KV heads 2i (lanes [0, 128)) and 2i+1 (lanes [128, 256)), and whose Q packs each 128-wide
// q head into the half of its KV head: with r = n_head/n_head_kv (even), q head h holds [q, 0] when h % r < r/2 and
// [0, q] otherwise. Every logit is then the 128-wide one (the zero half meets the other KV head).
// Contract: Q is zero in the other half, and only the real half of each output row is defined (a backend may leave the
// other half zero instead of the other KV head's values). The LSE (src[9]), mask and sinks are unchanged.
// Slot: op_params[15] = GGML_INKSJ_MAGIC (free on SJ-KVaRN nodes; distinct from GGML_INKREL_MAGIC). Backends that do
// not read the marker compute the full packed attention, which agrees on the real halves.
// Header-only so that ggml.h stays untouched.

#include "ggml.h"
#include "ggml-fa-mask.h" // GGML_FA_MASK_ARBITRARY_BIT (bit 30 of the same slot)

#define GGML_INKSJ_PARAM 15
#define GGML_INKSJ_MAGIC 0x494b53

static inline bool ggml_flash_attn_ext_is_inksj(const struct ggml_tensor * a) {
    return a->op == GGML_OP_FLASH_ATTN_EXT && a->src[6] != NULL && a->op_params[GGML_INKSJ_PARAM] == GGML_INKSJ_MAGIC;
}

static inline void ggml_flash_attn_ext_set_inksj(struct ggml_tensor * a) {
    GGML_ASSERT(a->op == GGML_OP_FLASH_ATTN_EXT && a->src[6] != NULL && a->op_params[GGML_INKSJ_PARAM] == 0);
    const struct ggml_tensor * q = a->src[0];
    const struct ggml_tensor * k = a->src[1];
    GGML_ASSERT(q->ne[0] == 256 && k->ne[0] == 256 && a->src[2]->ne[0] == 256 && q->ne[2] % k->ne[2] == 0 && (q->ne[2]/k->ne[2]) % 2 == 0);
    a->op_params[GGML_INKSJ_PARAM] = GGML_INKSJ_MAGIC;
}

// the lanes [128*half, 128*half + 128) of q head h hold its real values (r = n_head/n_head_kv)
static inline int ggml_inksj_half(int h, int r) {
    return h % r >= r/2 ? 1 : 0;
}// INKKV far visible end: bits 8..31 of the fork flags entry (desc[15], GGML_SJKVARN_DESC_FLAGS_FORK; bits 0-1 are the
// TILE_SKIP / STAGE_ALL flags) of a far node's desc. > 0: no query of the node sees a mask column >= the end, and the
// SJ-KVaRN stream decode kernel skips the ring strips past it (fully masked, so exact). 0: no bound.
#define GGML_INKSJ_DESC_FLAGS    15
#define GGML_INKSJ_FAR_END_SHIFT 8
// Bit 2 of the same entry, attention nodes on the ring of a sliding window (no sealed cells): desc[GGML_SJKVARN_DESC_B_OLD], an entry that only seals read,
// names the strips of 16 cells in which a query may see a cell: first | count << 16. They go round behind the visible end, desc[GGML_SJKVARN_DESC_N]. A hint: the
// mask decides, and a reader may look at every strip
#define GGML_INKSJ_DESC_FLAG_ARC 4



// INKKV candidate A (LLAMA_INKKV_KUNROT, opt-in): the cache holds K in the un-rotated basis (V stays rotated). A fused-
// rotation SJ-KVaRN node (op_params[GGML_SJKVARN_ROT_PARAM] == 256) flagged here takes Q un-rotated and keeps it so (no
// Q rotation anywhere: Q.K needs both in one basis), and still un-rotates its output (V basis). Its own bit of
// op_params[13] (no FA slot is free): bit 29. The INKPREFILL D128 marker (ggml-inksjd128.h, magic 0x494b44) owns bits
// 0..23 and TREE1SEQ (ggml-fa-mask.h) bit 30, so a node may carry KUNROT and D128 together (the D128 path then skips
// its K un-rotate). Set only on one-stream nodes (the interleaved multi-stream count uses the whole slot: the setter
// asserts the rest of the slot is clear). Backends that do not read the flag would rotate Q against an un-rotated K:
// the CUDA SJ paths read it.
#define GGML_INKSJ_KUNROT_PARAM 13
#define GGML_INKSJ_KUNROT_BIT   0x20000000

static inline bool ggml_flash_attn_ext_is_sj_kunrot(const struct ggml_tensor * a) {
    // (interleaved multi-stream nodes hold per-stream counts in the slot: never KUNROT, the setters assert so)
    return a->op == GGML_OP_FLASH_ATTN_EXT && a->src[6] != NULL && !(a->src[0]->ne[3] > 1 && a->src[8] == NULL) &&
        (a->op_params[GGML_INKSJ_KUNROT_PARAM] & GGML_INKSJ_KUNROT_BIT) != 0;
}

static inline void ggml_flash_attn_ext_set_sj_kunrot(struct ggml_tensor * a) {
    GGML_ASSERT(a->op == GGML_OP_FLASH_ATTN_EXT && a->src[6] != NULL && (a->op_params[GGML_INKSJ_KUNROT_PARAM] & ~GGML_FA_MASK_ARBITRARY_BIT) == 0);
    a->op_params[GGML_INKSJ_KUNROT_PARAM] |= GGML_INKSJ_KUNROT_BIT;
}

// SJKV128-HALF: one half of a decode-split head-pair node (llama-graph build_attn, SJKV128 decode split). An SJ-KVaRN FA
// node (src[6] set, D 256) whose q heads all hold their real values in lanes [128*side, 128*side + 128) and zero in the
// other half. Contract: only that half of each output row is defined (a backend may write zeros in the other half), so
// a backend may read and multiply only the half's 128 channels of K and V. The LSE (src[9]), mask and sinks are unchanged.
// Slot: op_params[15] = GGML_INKSJ_HALF_MAGIC + side (free on these nodes: they never carry the pair-packed INKSJ marker
// nor INKREL). Backends that do not read the marker compute the full 256-wide attention, which agrees on the real half.
#define GGML_INKSJ_HALF_MAGIC 0x494b30 // + side (0 or 1)
// GLIMLSA-RES: + 2 + side = the same half node, not the first sub-node of its decode split. All sub-nodes of one split
// read the same records with the same mask, so a backend that resolves the walked records into resident slots
// (LLAMA_LSA_RESIDENT strip slots) does it once, on the first sub-node, and the followers read the slot table as left.
#define GGML_INKSJ_HALF_FOLLOW 2

static inline int ggml_flash_attn_ext_sj_half(const struct ggml_tensor * a) {
    if (a->op != GGML_OP_FLASH_ATTN_EXT || a->src[6] == NULL) {
        return -1;
    }
    const int32_t v = a->op_params[GGML_INKSJ_PARAM] - GGML_INKSJ_HALF_MAGIC;
    return v >= 0 && v <= GGML_INKSJ_HALF_FOLLOW + 1 ? (v & 1) : -1;
}

// true on a decode-split half node after the first one of its split (same mask, same records)
static inline bool ggml_flash_attn_ext_sj_half_follower(const struct ggml_tensor * a) {
    if (a->op != GGML_OP_FLASH_ATTN_EXT || a->src[6] == NULL) {
        return false;
    }
    const int32_t v = a->op_params[GGML_INKSJ_PARAM] - GGML_INKSJ_HALF_MAGIC;
    return v == GGML_INKSJ_HALF_FOLLOW || v == GGML_INKSJ_HALF_FOLLOW + 1;
}

static inline void ggml_flash_attn_ext_set_sj_half(struct ggml_tensor * a, int side) {
    GGML_ASSERT(a->op == GGML_OP_FLASH_ATTN_EXT && a->src[6] != NULL && a->op_params[GGML_INKSJ_PARAM] == 0);
    GGML_ASSERT((side == 0 || side == 1) && a->src[0]->ne[0] == 256 && a->src[1]->ne[0] == 256 && a->src[2]->ne[0] == 256);
    a->op_params[GGML_INKSJ_PARAM] = GGML_INKSJ_HALF_MAGIC + side;
}

// mark a half node (ggml_flash_attn_ext_set_sj_half first) as a follower of the first sub-node of its split
static inline void ggml_flash_attn_ext_set_sj_half_follower(struct ggml_tensor * a) {
    GGML_ASSERT(ggml_flash_attn_ext_sj_half(a) >= 0 && !ggml_flash_attn_ext_sj_half_follower(a));
    a->op_params[GGML_INKSJ_PARAM] += GGML_INKSJ_HALF_FOLLOW;
}
