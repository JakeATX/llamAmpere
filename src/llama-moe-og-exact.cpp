// Exact router-first overlapped MoE miss copy for NemoChonk ONEGRAPH (LLAMA_NANO_EXACT_PF=1, default off).
// See src/llama-moe-og-exact.h and ggml/src/ggml-cuda/moe-og-exact.cu for full byte/time math and invariants.

#include "llama-moe-og-exact.h"
#include "llama-impl.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

bool llama_moe_og_exact_enabled() {
    const char * e = getenv("LLAMA_NANO_EXACT_PF");
    return e != nullptr && e[0] != '\0' && atoi(e) != 0;
}

bool llama_moe_og_exact_proj_enabled() {
    if (!llama_moe_og_exact_enabled()) {
        return false;
    }
    const char * e = getenv("LLAMA_NANO_EXACT_PF_PROJ");
    return e != nullptr && e[0] != '\0' && atoi(e) != 0;
}

bool llama_moe_og_exact_verify_enabled() {
    if (!llama_moe_og_exact_enabled()) {
        return false;
    }
    // S1: default OFF even when LLAMA_NANO_EXACT_PF=1 so plain decode reserves 0 staging slots (0 MiB VRAM tax).
    const char * e = getenv("LLAMA_NANO_EXACT_PF_VERIFY");
    return e != nullptr && e[0] != '\0' && atoi(e) != 0;
}

int32_t llama_moe_og_exact_vstage_slots() {
    const char * e = getenv("LLAMA_NANO_EXACT_PF_VSTAGE");
    if (!e || !e[0]) {
        return 30;
    }
    const int32_t v = (int32_t) atoi(e);
    return v < 0 ? 0 : (v > GGML_MOE_OG_MAX_IDS ? GGML_MOE_OG_MAX_IDS : v);
}

int32_t llama_moe_og_effective_verify_prefix(
        bool    verify_enabled,
        int32_t verify_guaranteed,
        int32_t n_tokens,
        int32_t n_seqs_unq,
        int32_t n_expert_used,
        int32_t vstage_slots,
        int32_t verify_skip_prefix,
        bool    verify_is_replay) {
    if (!verify_enabled || verify_guaranteed < 1 || verify_skip_prefix < 0 || n_tokens < 2 || n_tokens > 8 ||
            n_seqs_unq != 1 || n_expert_used < 1 || vstage_slots <= 0) {
        return 0;
    }
    if ((int64_t) n_tokens * n_expert_used > GGML_MOE_OG_MAX_IDS) {
        return 0;
    }
    if (verify_skip_prefix > GGML_MOE_OG_VERIFY_META_SKIP_MASK ||
            !ggml_moe_og_verify_shape_valid(n_tokens, verify_guaranteed,
                    ggml_moe_og_verify_pack_meta(verify_skip_prefix, verify_is_replay))) {
        return 0;
    }
    if (!verify_is_replay && (int64_t) (n_tokens - verify_guaranteed) * n_expert_used > vstage_slots) {
        return 0;
    }
    return verify_guaranteed;
}

bool llama_moe_og_exact_profile_enabled() {
    if (!llama_moe_og_exact_enabled()) {
        return false;
    }
    const char * e = getenv("LLAMA_NANO_EXACT_PF_PROFILE");
    return e != nullptr && e[0] != '\0' && atoi(e) != 0;
}

int32_t llama_moe_og_exact_blocks() {
    const char * e = getenv("LLAMA_NANO_EXACT_PF_BLOCKS");
    if (!e || !e[0]) {
        return 16;
    }
    const int32_t v = (int32_t) atoi(e);
    return v < 1 ? 1 : (v > 64 ? 64 : v);
}

static bool exact_map_valid(const ggml_tensor * map, int32_t row) {
    if (!map || map->type != GGML_TYPE_I32 || !ggml_is_contiguous(map)) {
        return false;
    }
    if (map->ne[0] <= 0 || map->ne[1] <= 0 || map->ne[2] != 1 || map->ne[3] != 1) {
        return false;
    }
    if (map->ne[0] > INT32_MAX || map->ne[1] > INT32_MAX || map->ne[0] * map->ne[1] > INT32_MAX) {
        return false;
    }
    if (map->nb[0] != sizeof(int32_t) || map->nb[1] != (size_t) map->ne[0] * sizeof(int32_t)) {
        return false;
    }
    return row >= 0 && row < map->ne[1];
}

static bool exact_ctrl_valid(const ggml_tensor * ctrl, size_t min_bytes) {
    if (!ctrl || !ggml_is_contiguous(ctrl) || ggml_nbytes(ctrl) < min_bytes) {
        return false;
    }
    if (ctrl->data != nullptr && (((uintptr_t) ctrl->data & 7u) != 0u)) {
        return false;
    }
    return true;
}

static bool exact_bank_shape_ok(const ggml_tensor * b, int32_t min_slots) {
    if (!b || min_slots <= 0 || ggml_nbytes(b) == 0 || b->ne[3] != 1) {
        return false;
    }
    if (b->ne[2] >= min_slots && b->nb[2] > 0 && (size_t) b->ne[2] * b->nb[2] <= ggml_nbytes(b)) {
        return true;
    }
    if (b->ne[2] == 1 && b->ne[1] >= min_slots && b->nb[1] > 0 && (size_t) b->ne[1] * b->nb[1] <= ggml_nbytes(b)) {
        return true;
    }
    return false;
}

static ggml_tensor * build_exact_node(
        ggml_context * ctx,
        ggml_tensor  * src0,
        ggml_tensor  * map,
        ggml_tensor  * ctrl,
        void         * ring_dev,
        int32_t        row,
        int32_t        layer,
        int32_t        n_slots,
        int32_t        n_used,
        int32_t        timeout_ms,
        int32_t        op_mode,
        ggml_tensor  * src3 = nullptr) {
    if (!ctx || !src0 || !ring_dev || !ggml_is_contiguous(src0) || src0->type != GGML_TYPE_I32 ||
            layer < 0 || n_slots <= 0 || n_used <= 0) {
        return nullptr;
    }
    if (!exact_map_valid(map, row) || !ggml_moe_og_exact_layer_fits(map->ne[1], layer) || !exact_ctrl_valid(ctrl, GGML_MOE_OG_CTRL_BYTES_EXACT)) {
        return nullptr;
    }
    if (op_mode < GGML_MOE_OG_MODE_EXACT_BEGIN || op_mode > GGML_MOE_OG_MODE_EXACT_VERIFY) {
        return nullptr;
    }
    const int64_t n_ids = ggml_nelements(src0);
    if (n_ids < 1 || n_ids > GGML_MOE_OG_MAX_IDS || (n_ids % n_used) != 0) {
        return nullptr;
    }
    if (op_mode == GGML_MOE_OG_MODE_EXACT_VERIFY && (n_ids / n_used) < 2) {
        return nullptr;
    }
    ggml_tensor * node = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_ids);
    int32_t op_p[8] = { row, layer, n_slots, n_used, timeout_ms, op_mode, 0, 0 };
    const int64_t ring_i = (int64_t) (intptr_t) ring_dev;
    memcpy(op_p + 6, &ring_i, sizeof(ring_i));
    memcpy(node->op_params, op_p, sizeof(op_p));
    node->op     = GGML_OP_MOE_OG_SLOTS;
    node->src[0] = src0;
    node->src[1] = map;
    node->src[2] = ctrl;
    node->src[3] = src3;
    return node;
}

ggml_tensor * llama_moe_og_exact_build_begin(
        ggml_context * ctx,
        ggml_tensor  * ids,
        ggml_tensor  * map,
        ggml_tensor  * ctrl,
        void         * ring_dev,
        int32_t        row,
        int32_t        layer,
        int32_t        n_slots,
        int32_t        n_used,
        int32_t        timeout_ms,
        ggml_tensor  * down_bank,
        ggml_tensor  * up_bank,
        ggml_tensor  * gate_bank,
        bool           proj_pipe) {
    const bool dn_ok = exact_bank_shape_ok(down_bank, n_slots);
    const bool up_ok = exact_bank_shape_ok(up_bank, n_slots);
    const bool gt_ok = exact_bank_shape_ok(gate_bank, n_slots);
    if ((down_bank && !dn_ok) || (up_bank && !up_ok) || (gate_bank && !gt_ok)) {
        return nullptr;
    }
    if (!dn_ok && !up_ok && !gt_ok) {
        return nullptr;
    }
    if (proj_pipe && (!dn_ok || (!up_ok && !gt_ok))) {
        return nullptr;
    }
    ggml_tensor * node = build_exact_node(ctx, ids, map, ctrl, ring_dev, row, layer, n_slots, n_used, timeout_ms,
            GGML_MOE_OG_MODE_EXACT_BEGIN, down_bank);
    if (node != nullptr) {
        node->src[4] = up_bank;
        node->src[5] = gate_bank;
        const int32_t flags = proj_pipe ? GGML_MOE_OG_EXACT_FLAG_PROJ_PIPE : 0;
        memcpy((int32_t *) node->op_params + 8, &flags, sizeof(flags));
    }
    return node;
}

ggml_tensor * llama_moe_og_exact_build_wait(
        ggml_context * ctx,
        ggml_tensor  * begin_slots,
        ggml_tensor  * map,
        ggml_tensor  * ctrl,
        void         * ring_dev,
        int32_t        row,
        int32_t        layer,
        int32_t        n_slots,
        int32_t        n_used,
        int32_t        timeout_ms,
        ggml_tensor  * ids_keep) {
    return build_exact_node(ctx, begin_slots, map, ctrl, ring_dev, row, layer, n_slots, n_used, timeout_ms,
            GGML_MOE_OG_MODE_EXACT_WAIT, ids_keep);
}

ggml_tensor * llama_moe_og_exact_build_wait_up(
        ggml_context * ctx,
        ggml_tensor  * begin_slots,
        ggml_tensor  * map,
        ggml_tensor  * ctrl,
        void         * ring_dev,
        int32_t        row,
        int32_t        layer,
        int32_t        n_slots,
        int32_t        n_used,
        int32_t        timeout_ms,
        ggml_tensor  * ids_keep) {
    return build_exact_node(ctx, begin_slots, map, ctrl, ring_dev, row, layer, n_slots, n_used, timeout_ms,
            GGML_MOE_OG_MODE_EXACT_WAIT_UP, ids_keep);
}

ggml_tensor * llama_moe_og_exact_build_wait_down(
        ggml_context * ctx,
        ggml_tensor  * up_slots,
        ggml_tensor  * map,
        ggml_tensor  * ctrl,
        void         * ring_dev,
        int32_t        row,
        int32_t        layer,
        int32_t        n_slots,
        int32_t        n_used,
        int32_t        timeout_ms) {
    return build_exact_node(ctx, up_slots, map, ctrl, ring_dev, row, layer, n_slots, n_used, timeout_ms,
            GGML_MOE_OG_MODE_EXACT_WAIT_DOWN);
}

ggml_tensor * llama_moe_og_exact_build_verify(
        ggml_context * ctx,
        ggml_tensor  * ids,
        ggml_tensor  * map,
        ggml_tensor  * ctrl,
        void         * ring_dev,
        int32_t        row,
        int32_t        layer,
        int32_t        n_slots,
        int32_t        n_used,
        int32_t        timeout_ms,
        int32_t        n_guaranteed,
        ggml_tensor  * down_bank,
        ggml_tensor  * up_bank,
        ggml_tensor  * gate_bank,
        int32_t        n_skip_prefix,
        bool           is_replay) {
    const bool dn_ok = exact_bank_shape_ok(down_bank, n_slots);
    const bool up_ok = exact_bank_shape_ok(up_bank, n_slots);
    const bool gt_ok = exact_bank_shape_ok(gate_bank, n_slots);
    if ((down_bank && !dn_ok) || (up_bank && !up_ok) || (gate_bank && !gt_ok)) {
        return nullptr;
    }
    if (!dn_ok && !up_ok && !gt_ok) {
        return nullptr;
    }
    if (!ids || n_used <= 0 || n_skip_prefix < 0 || n_skip_prefix > GGML_MOE_OG_VERIFY_META_SKIP_MASK) {
        return nullptr;
    }
    const int64_t n_ids = ggml_nelements(ids);
    if (n_ids < 2 || (n_ids % n_used) != 0) {
        return nullptr;
    }
    const int64_t n_rows = n_ids / n_used;
    const int32_t replay_meta = ggml_moe_og_verify_pack_meta(n_skip_prefix, is_replay ? 1 : 0);
    if (!ggml_moe_og_verify_shape_valid(n_rows, n_guaranteed, replay_meta)) {
        return nullptr;
    }
    ggml_tensor * node = build_exact_node(ctx, ids, map, ctrl, ring_dev, row, layer, n_slots, n_used, timeout_ms,
            GGML_MOE_OG_MODE_EXACT_VERIFY, down_bank);
    if (node != nullptr) {
        node->src[4] = up_bank;
        node->src[5] = gate_bank;
        memcpy((int32_t *) node->op_params + 8, &n_guaranteed, sizeof(n_guaranteed));
        memcpy((int32_t *) node->op_params + 9, &replay_meta,  sizeof(replay_meta));
    }
    return node;
}

bool llama_moe_og_exact_validate_op(const ggml_tensor * op) {
    if (!op || op->op != GGML_OP_MOE_OG_SLOTS || op->type != GGML_TYPE_I32 || !ggml_is_contiguous(op)) {
        return false;
    }
    const ggml_tensor * ids  = op->src[0];
    const ggml_tensor * map  = op->src[1];
    const ggml_tensor * ctrl = op->src[2];
    if (!ids || !ggml_is_contiguous(ids)) {
        return false;
    }
    const int32_t * p = (const int32_t *) op->op_params;
    const int32_t row     = p[0];
    const int32_t layer   = p[1];
    const int32_t n_slots = p[2];
    const int32_t n_used  = p[3];
    const int32_t op_mode = p[5];
    int64_t ring_i = 0;
    memcpy(&ring_i, p + 6, sizeof(ring_i));
    if (ring_i == 0 || layer < 0 || n_slots <= 0 || n_used <= 0 || !exact_map_valid(map, row)) {
        return false;
    }
    if (op_mode == GGML_MOE_OG_MODE_SLOTS || op_mode == GGML_MOE_OG_EARLY) {
        if (!exact_ctrl_valid(ctrl, GGML_MOE_OG_CTRL_BYTES) || ids->type != GGML_TYPE_I32) {
            return false;
        }
        const int64_t n_ids = ggml_nelements(ids);
        return n_ids >= 1 && n_ids <= GGML_MOE_OG_RECORD_IDS && (n_ids % n_used) == 0 && ggml_nelements(op) == n_ids;
    }
    if (op_mode == GGML_MOE_OG_MODE_PF_SUBMIT) {
        if (!exact_ctrl_valid(ctrl, GGML_MOE_OG_CTRL_BYTES)) {
            return false;
        }
        if (ids->type == GGML_TYPE_F32) {
            return ids->ne[0] == map->ne[0] && ids->ne[0] <= 512 && ids->ne[1] >= 1 && ids->ne[1] <= 8 &&
                   ids->ne[2] == 1 && ids->ne[3] == 1;
        }
        return ids->type == GGML_TYPE_I32 && ggml_nelements(ids) >= 1 && ggml_nelements(ids) <= GGML_MOE_OG_MAX_IDS;
    }
    if (op_mode >= GGML_MOE_OG_MODE_EXACT_BEGIN && op_mode <= GGML_MOE_OG_MODE_EXACT_VERIFY) {
        if (!ggml_moe_og_exact_layer_fits(map->ne[1], layer) || !exact_ctrl_valid(ctrl, GGML_MOE_OG_CTRL_BYTES_EXACT) || ids->type != GGML_TYPE_I32) {
            return false;
        }
        const int64_t n_ids = ggml_nelements(ids);
        if (n_ids < 1 || n_ids > GGML_MOE_OG_MAX_IDS || (n_ids % n_used) != 0 || ggml_nelements(op) != n_ids) {
            return false;
        }
        if (op_mode == GGML_MOE_OG_MODE_EXACT_BEGIN || op_mode == GGML_MOE_OG_MODE_EXACT_VERIFY) {
            const bool dn_ok = exact_bank_shape_ok(op->src[3], n_slots);
            const bool up_ok = exact_bank_shape_ok(op->src[4], n_slots);
            const bool gt_ok = exact_bank_shape_ok(op->src[5], n_slots);
            if ((op->src[3] && !dn_ok) || (op->src[4] && !up_ok) || (op->src[5] && !gt_ok)) {
                return false;
            }
            if (!dn_ok && !up_ok && !gt_ok) {
                return false;
            }
            if (op_mode == GGML_MOE_OG_MODE_EXACT_BEGIN) {
                const bool proj_pipe = (p[8] & GGML_MOE_OG_EXACT_FLAG_PROJ_PIPE) != 0;
                if (proj_pipe && (!dn_ok || (!up_ok && !gt_ok))) {
                    return false;
                }
            } else {
                const int64_t n_rows = n_ids / n_used;
                if (!ggml_moe_og_verify_shape_valid(n_rows, p[8], p[9])) {
                    return false;
                }
            }
        }
        return true;
    }
    return false;
}

bool llama_moe_og_exact_preflight_layer_ops(
        ggml_backend_t        be,
        ggml_context        * probe_ctx,
        const ggml_tensor   * probe_verify_op,
        ggml_tensor         * probe_ids_2d,
        ggml_tensor * const * cached_experts,
        const uint8_t       * expert_is_down,
        size_t                n_experts) {
    if (!be || !probe_ctx || !probe_verify_op || !probe_ids_2d || !cached_experts || !expert_is_down || n_experts == 0) {
        return false;
    }
    if (!llama_moe_og_exact_validate_op(probe_verify_op) || !ggml_backend_supports_op(be, probe_verify_op)) {
        return false;
    }
    const int64_t n_used   = probe_ids_2d->ne[0];
    const int64_t n_tokens = probe_ids_2d->ne[1];
    for (size_t i = 0; i < n_experts; ++i) {
        ggml_tensor * experts = cached_experts[i];
        if (experts == nullptr) {
            return false;
        }
        ggml_tensor * b = ggml_new_tensor_3d(probe_ctx, GGML_TYPE_F32,
                experts->ne[0], expert_is_down[i] != 0 ? n_used : 1, n_tokens);
        if (!ggml_backend_supports_op(be, ggml_mul_mat_id(probe_ctx, experts, b, probe_ids_2d))) {
            return false;
        }
    }
    return true;
}

bool llama_moe_og_validate_copy_coverage(
        const llama_moe_og_layer_geom    & geom,
        const llama_moe_og_expected_fill * fills,
        int32_t                            n_fills,
        const ggml_moe_og_copy           * copies,
        int32_t                            n_copy,
        bool                               require_split_phases) {
    if (n_fills < 0 || n_fills > GGML_MOE_OG_MAX_IDS || n_copy < 0 || n_copy > GGML_MOE_OG_MAX_COPY) {
        return false;
    }
    if (n_fills == 0) {
        return n_copy == 0;
    }
    if (!fills || !copies || n_copy == 0 || geom.n_proj <= 0 || geom.n_proj > LLAMA_MOE_OG_EXACT_MAX_BANKS) {
        return false;
    }
    // Distinct valid (expert, slot) targets
    for (int32_t i = 0; i < n_fills; ++i) {
        if (fills[i].expert < 0 || fills[i].slot < 0) {
            return false;
        }
        for (int32_t j = 0; j < i; ++j) {
            if (fills[j].expert == fills[i].expert || fills[j].slot == fills[i].slot) {
                return false;
            }
        }
    }
    // Validate bank geometry & pairwise non-overlap of projection banks
    struct span_u64 { uint64_t lo; uint64_t hi; };
    span_u64 bank_spans[LLAMA_MOE_OG_EXACT_MAX_BANKS];
    int32_t n_up_proj = 0;
    int32_t n_dn_proj = 0;
    for (int32_t p = 0; p < geom.n_proj; ++p) {
        const llama_moe_og_proj_geom & g = geom.proj[p];
        if (g.bank_base == 0 || g.bank_stride == 0 || g.max_slots <= 0 || g.host_alias_invalid) {
            return false;
        }
        if (!g.ram_tier && (g.host_base == 0 || g.host_stride == 0)) {
            return false; // fail-closed: direct host projections require valid mapped host source identity
        }
        const uint64_t total = (uint64_t) g.max_slots * g.bank_stride;
        if (total / g.bank_stride != (uint64_t) g.max_slots || g.bank_base + total <= g.bank_base) {
            return false;
        }
        bank_spans[p] = { g.bank_base, g.bank_base + total };
        if (g.is_down) { n_dn_proj++; } else { n_up_proj++; }
        for (int32_t q = 0; q < p; ++q) {
            if (bank_spans[p].lo < bank_spans[q].hi && bank_spans[q].lo < bank_spans[p].hi) {
                return false;
            }
        }
    }
    if (require_split_phases && (n_up_proj == 0 || n_dn_proj == 0)) {
        return false;
    }

    // Validate non-zero, non-wrapping, pairwise non-overlapping source AND destination spans
    span_u64 src_spans[GGML_MOE_OG_MAX_COPY];
    span_u64 dst_spans[GGML_MOE_OG_MAX_COPY];
    for (int32_t c = 0; c < n_copy; ++c) {
        const uint64_t s = copies[c].src;
        const uint64_t d = copies[c].dst;
        const uint64_t b = copies[c].bytes;
        if (s == 0 || d == 0 || b == 0 || s + b <= s || d + b <= d) {
            return false;
        }
        src_spans[c] = { s, s + b };
        dst_spans[c] = { d, d + b };
    }
    auto by_lo = [](const span_u64 & a, const span_u64 & b) {
        return a.lo != b.lo ? a.lo < b.lo : a.hi < b.hi;
    };
    std::sort(src_spans, src_spans + n_copy, by_lo);
    std::sort(dst_spans, dst_spans + n_copy, by_lo);
    for (int32_t c = 1; c < n_copy; ++c) {
        if (src_spans[c].lo < src_spans[c - 1].hi || dst_spans[c].lo < dst_spans[c - 1].hi) {
            return false;
        }
    }

    // Per-projection exact slot coverage (accounting for coalesced multi-slot runs) & fail-closed source identity
    uint64_t cov[LLAMA_MOE_OG_EXACT_MAX_BANKS] = {};
    for (int32_t c = 0; c < n_copy; ++c) {
        const uint64_t s = copies[c].src;
        const uint64_t d = copies[c].dst;
        const uint64_t b = copies[c].bytes;
        int32_t p_hit = -1;
        for (int32_t p = 0; p < geom.n_proj; ++p) {
            if (d >= bank_spans[p].lo && d + b <= bank_spans[p].hi) {
                p_hit = p;
                break;
            }
        }
        if (p_hit < 0) {
            return false;
        }
        const llama_moe_og_proj_geom & g = geom.proj[p_hit];
        const uint64_t off = d - g.bank_base;
        if ((off % g.bank_stride) != 0ULL || (b % g.bank_stride) != 0ULL) {
            return false;
        }
        const uint64_t slot0 = off / g.bank_stride;
        const uint64_t k_run = b / g.bank_stride;
        if (k_run == 0ULL || slot0 + k_run > (uint64_t) g.max_slots) {
            return false;
        }
        for (uint64_t j = 0; j < k_run; ++j) {
            const int32_t sl = (int32_t) (slot0 + j);
            int32_t m_hit = -1;
            for (int32_t m = 0; m < n_fills; ++m) {
                if (fills[m].slot == sl) {
                    m_hit = m;
                    break;
                }
            }
            if (m_hit < 0) {
                return false; // wrong-slot or unplanned extra copy
            }
            const uint64_t bit = 1ULL << m_hit;
            if ((cov[p_hit] & bit) != 0ULL) {
                return false; // duplicate slot coverage
            }
            const uint64_t act_src = s + j * g.bank_stride;
            if (fills[m_hit].expected_src[p_hit] != 0ULL) {
                if (k_run > 1ULL || act_src != fills[m_hit].expected_src[p_hit]) {
                    return false; // RAM-tier source identity mismatch
                }
            } else if (g.ram_tier) {
                return false; // fail-closed: RAM-tier fill missing resolved source identity
            } else {
                const uint64_t exp_src = g.host_base + (uint64_t) fills[m_hit].expert * g.host_stride;
                if (act_src != exp_src) {
                    return false; // source-address mismatch (wrong expert, swapped projection, or bad coalescing)
                }
            }
            cov[p_hit] |= bit;
        }
    }

    const uint64_t want_mask = (n_fills == 64) ? ~0ULL : ((1ULL << n_fills) - 1ULL);
    for (int32_t p = 0; p < geom.n_proj; ++p) {
        if (cov[p] != want_mask) {
            return false;
        }
    }
    return true;
}

static bool exact_row_in_group_mask(int32_t r, const uint64_t mask[2]) {
    if (mask[0] == 0ULL && mask[1] == 0ULL) {
        return true; // unspecified mask => check all map rows
    }
    if (r < 0 || r >= 128) {
        return false;
    }
    return ((mask[r >> 6] >> (r & 63)) & 1ULL) != 0ULL;
}

bool llama_moe_og_validate_response(
        const ggml_moe_og_rec                 & rec,
        bool                                    is_verify,
        int32_t                                 vstage_slots,
        int32_t                                 n_expert,
        int32_t                                 n_rows,
        const int32_t                         * pre_table,
        const llama_moe_og_layer_geom         * layer_geom,
        const std::pair<int32_t, int32_t>     * raw_upd,
        size_t                                  n_raw_upd,
        int32_t                                 has_out_slots,
        const int32_t                         * out_slots_buf,
        const ggml_moe_og_copy                * copies,
        size_t                                  n_copies,
        const llama_moe_og_expected_fill      * ram_fills,
        int32_t                                 n_ram_fills,
        int32_t                               & out_reason,
        int32_t                               & out_bad_k,
        int32_t                               & out_bad_v) {
    out_reason = 0;
    out_bad_k  = -1;
    out_bad_v  = 0;

    if (!pre_table || n_expert <= 0 || n_rows <= 0 || rec.row < 0 || rec.row >= n_rows ||
            rec.n_slots <= 0 || rec.n_ids < 0 || rec.n_ids > GGML_MOE_OG_MAX_IDS) {
        out_reason = 64;
        return false;
    }
    if (n_copies > GGML_MOE_OG_MAX_COPY) {
        out_reason = 4;
        return false;
    }
    if (n_raw_upd > GGML_MOE_OG_MAX_UPD) {
        out_reason = 8;
        return false;
    }
    const size_t table_size = (size_t) n_rows * (size_t) n_expert;
    const uint64_t zero_mask[2] = { 0ULL, 0ULL };
    const uint64_t * gmask = (layer_geom != nullptr) ? layer_geom->group_row_mask : zero_mask;

    auto in_group = [&](int32_t row) {
        if (n_rows > GGML_MOE_OG_PF_MAX_LAYERS && layer_geom && !layer_geom->group_rows.empty()) {
            const auto & rows = layer_geom->group_rows;
            return std::find(rows.begin(), rows.end(), row) != rows.end();
        }
        return exact_row_in_group_mask(row, gmask);
    };

    // 1. Require unique, in-bounds wire update keys inside this layer's bank group.
    for (size_t i = 0; i < n_raw_upd; ++i) {
        const int32_t k = raw_upd[i].first;
        const int32_t v = raw_upd[i].second;
        if (k < 0 || (size_t) k >= table_size || v < 0) {
            out_reason = 1;
            out_bad_k  = k;
            out_bad_v  = v;
            return false;
        }
        const int32_t r = k / n_expert;
        if (!in_group(r)) {
            out_reason = 1;
            out_bad_k  = k;
            out_bad_v  = v;
            return false;
        }
        for (size_t j = 0; j < i; ++j) {
            if (raw_upd[j].first == k) {
                out_reason = 1; // duplicate wire update key rejected
                out_bad_k  = k;
                out_bad_v  = v;
                return false;
            }
        }
    }

    auto post_map_val = [&](int32_t key) -> int32_t {
        for (size_t i = 0; i < n_raw_upd; ++i) {
            if (raw_upd[i].first == key) {
                return raw_upd[i].second;
            }
        }
        return pre_table[key];
    };

    // 2. Classify pre-update active hits & misses, require unchanged active hits, valid targets,
    //    and distinct slots for distinct active experts across BOTH hits and misses.
    const int32_t max_vs = std::max<int32_t>(0, std::min<int32_t>(vstage_slots, GGML_MOE_OG_MAX_IDS));
    int32_t active_exp[GGML_MOE_OG_MAX_IDS];
    int32_t active_dst[GGML_MOE_OG_MAX_IDS];
    int32_t n_active_uniq = 0;
    llama_moe_og_expected_fill expected[GGML_MOE_OG_MAX_IDS];
    int32_t n_exp_fills = 0;

    if (rec.need) {
        if (n_copies == 0 || (is_verify && (!has_out_slots || !out_slots_buf))) {
            out_reason = 64;
            return false;
        }
    }

    for (int32_t i = 0; i < rec.n_ids; ++i) {
        const int32_t e = rec.ids[i];
        const bool valid_e = (e >= 0 && e < n_expert);
        const int32_t key  = valid_e ? (rec.row * n_expert + e) : -1;
        const int32_t pre  = valid_e ? pre_table[key] : -1;
        const bool active  = valid_e && pre >= 0;

        if (!active) {
            if (rec.need && is_verify && out_slots_buf && out_slots_buf[i] >= 0) {
                out_reason = 64;
                out_bad_k  = e;
                out_bad_v  = out_slots_buf[i];
                return false;
            }
            continue;
        }

        const int32_t post_m = post_map_val(key);
        int32_t dst_slot = post_m;
        if (rec.need && is_verify) {
            const int32_t s_out = out_slots_buf[i];
            if (s_out < 0 || s_out >= rec.n_slots + max_vs) {
                out_reason = 64;
                out_bad_k  = e;
                out_bad_v  = s_out;
                return false;
            }
            if (s_out < rec.n_slots) {
                if (post_m != s_out) {
                    out_reason = 64;
                    out_bad_k  = e;
                    out_bad_v  = s_out;
                    return false;
                }
            } else {
                if (post_m < rec.n_slots) {
                    out_reason = 64;
                    out_bad_k  = e;
                    out_bad_v  = s_out;
                    return false;
                }
            }
            dst_slot = s_out;
        } else if (rec.need) {
            if (post_m < 0 || post_m >= rec.n_slots) {
                out_reason = 64;
                out_bad_k  = e;
                out_bad_v  = post_m;
                return false;
            }
        }

        // Unchanged active hits: pre-update resident expert MUST keep its exact slot!
        if (pre < rec.n_slots) {
            if (post_m != pre || dst_slot != pre) {
                out_reason = 64;
                out_bad_k  = e;
                out_bad_v  = dst_slot;
                return false;
            }
        }

        int32_t u_idx = -1;
        for (int32_t j = 0; j < n_active_uniq; ++j) {
            if (active_exp[j] == e) {
                u_idx = j;
                break;
            }
        }
        if (u_idx >= 0) {
            if (active_dst[u_idx] != dst_slot) {
                out_reason = 64;
                out_bad_k  = e;
                out_bad_v  = dst_slot;
                return false;
            }
        } else {
            // Distinct slots for distinct active experts (catches live-hit collision & miss-miss collision!)
            for (int32_t j = 0; j < n_active_uniq; ++j) {
                if (active_dst[j] == dst_slot) {
                    out_reason = 64;
                    out_bad_k  = e;
                    out_bad_v  = dst_slot;
                    return false;
                }
            }
            active_exp[n_active_uniq] = e;
            active_dst[n_active_uniq] = dst_slot;
            n_active_uniq++;

            if (pre >= rec.n_slots) {
                llama_moe_og_expected_fill ef;
                ef.expert = e;
                ef.slot   = dst_slot;
                if (ram_fills != nullptr) {
                    for (int32_t rf = 0; rf < n_ram_fills; ++rf) {
                        if (ram_fills[rf].expert == e && ram_fills[rf].slot == dst_slot) {
                            for (int32_t p = 0; p < LLAMA_MOE_OG_EXACT_MAX_BANKS; ++p) {
                                ef.expected_src[p] = ram_fills[rf].expected_src[p];
                            }
                            break;
                        }
                    }
                }
                expected[n_exp_fills++] = ef;
            }
        }
    }

    if (!rec.need) {
        if (n_raw_upd > 0 || n_copies > 0) {
            out_reason = 2;
            return false;
        }
        return true;
    }

    if (n_exp_fills == 0) {
        out_reason = 64; // rec.need == 1 with 0 misses
        return false;
    }

    // 3. Validate wire permanent fills & evictions:
    //    - Every fill (v < n_slots) MUST correspond to a planned miss of this request and target a distinct slot.
    //    - Every displaced pooled owner in pre_table (any row in group_row_mask) MUST be explicitly invalidated
    //      by an eviction update (k_old -> v_empty >= n_slots) in raw_upd.
    //    - Every eviction update (v >= n_slots) MUST invalidate a pre-update resident owner of a filled slot.
    int32_t fill_slots[GGML_MOE_OG_MAX_IDS];
    int32_t fill_keys[GGML_MOE_OG_MAX_IDS];
    int32_t n_perm_fills = 0;
    int32_t evict_keys[GGML_MOE_OG_MAX_UPD];
    int32_t n_evicts = 0;
    uint64_t fill_bloom = 0ULL;

    for (size_t i = 0; i < n_raw_upd; ++i) {
        const int32_t k = raw_upd[i].first;
        const int32_t v = raw_upd[i].second;
        if (v < rec.n_slots) {
            const int32_t r = k / n_expert;
            const int32_t e = k % n_expert;
            if (r != rec.row) {
                out_reason = 64; // stealth fill into another row
                out_bad_k  = k;
                out_bad_v  = v;
                return false;
            }
            bool matches_miss = false;
            for (int32_t m = 0; m < n_exp_fills; ++m) {
                if (expected[m].expert == e && expected[m].slot == v) {
                    matches_miss = true;
                    break;
                }
            }
            if (!matches_miss || n_perm_fills >= GGML_MOE_OG_MAX_IDS) {
                out_reason = 64; // unplanned fill or slot mismatch
                out_bad_k  = k;
                out_bad_v  = v;
                return false;
            }
            for (int32_t j = 0; j < n_perm_fills; ++j) {
                if (fill_slots[j] == v) {
                    out_reason = 64; // two fills targeting same permanent slot
                    out_bad_k  = k;
                    out_bad_v  = v;
                    return false;
                }
            }
            fill_slots[n_perm_fills] = v;
            fill_keys[n_perm_fills]  = k;
            n_perm_fills++;
            fill_bloom |= (1ULL << (v & 63));
        } else {
            if (pre_table[k] < 0 || pre_table[k] >= rec.n_slots) {
                out_reason = 64; // evicting a non-resident key
                out_bad_k  = k;
                out_bad_v  = v;
                return false;
            }
            evict_keys[n_evicts++] = k;
        }
    }

    // Verify every permanent miss in expected[] has a corresponding permanent fill update
    for (int32_t m = 0; m < n_exp_fills; ++m) {
        if (expected[m].slot < rec.n_slots) {
            const int32_t want_k = rec.row * n_expert + expected[m].expert;
            bool found = false;
            for (int32_t j = 0; j < n_perm_fills; ++j) {
                if (fill_keys[j] == want_k && fill_slots[j] == expected[m].slot) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                out_reason = 64;
                out_bad_k  = want_k;
                out_bad_v  = expected[m].slot;
                return false;
            }
        }
    }

    // Verify every eviction's displaced slot is actually one of fill_slots[]
    for (int32_t ei = 0; ei < n_evicts; ++ei) {
        const int32_t old_s = pre_table[evict_keys[ei]];
        bool filled = false;
        for (int32_t j = 0; j < n_perm_fills; ++j) {
            if (fill_slots[j] == old_s) {
                filled = true;
                break;
            }
        }
        if (!filled) {
            out_reason = 64; // spurious eviction of un-reused slot
            out_bad_k  = evict_keys[ei];
            out_bad_v  = old_s;
            return false;
        }
    }

    // Scan pre_table across all pooled rows in group_row_mask: EVERY pre-existing owner of a filled slot
    // MUST be explicitly invalidated in evict_keys[]!
    if (n_perm_fills > 0) {
        for (int32_t r = 0; r < n_rows; ++r) {
            if (!in_group(r)) {
                continue;
            }
            const int32_t base = r * n_expert;
            for (int32_t e = 0; e < n_expert; ++e) {
                const int32_t old_s = pre_table[base + e];
                if (old_s < 0 || old_s >= rec.n_slots || ((fill_bloom >> (old_s & 63)) & 1ULL) == 0ULL) {
                    continue;
                }
                int32_t fi = -1;
                for (int32_t j = 0; j < n_perm_fills; ++j) {
                    if (fill_slots[j] == old_s) {
                        fi = j;
                        break;
                    }
                }
                if (fi < 0) {
                    continue;
                }
                const int32_t old_k = base + e;
                bool evicted = false;
                for (int32_t ei = 0; ei < n_evicts; ++ei) {
                    if (evict_keys[ei] == old_k) {
                        evicted = true;
                        break;
                    }
                }
                if (!evicted) {
                    out_reason = 64; // missing eviction invalidation of displaced pooled owner!
                    out_bad_k  = old_k;
                    out_bad_v  = old_s;
                    return false;
                }
            }
        }
    }

    // 4. Complete, non-overlapping copy & source-identity coverage check across all projections
    if (layer_geom != nullptr && layer_geom->n_proj > 0) {
        if (!llama_moe_og_validate_copy_coverage(
                *layer_geom, expected, n_exp_fills,
                copies, (int32_t) n_copies)) {
            out_reason = 128;
            return false;
        }
    }

    return true;
}

int32_t llama_moe_og_verify_classify(
        const int32_t             * ids,
        int32_t                     n_ids,
        int32_t                     n_used,
        int32_t                     n_expert,
        const int32_t             * slot_map_row,
        int32_t                     n_slots,
        int32_t                     n_guaranteed,
        llama_moe_og_verify_entry * out_entries,
        int32_t                     max_entries,
        int32_t                     n_skip_prefix) {
    if (!ids || !out_entries || n_ids <= 0 || n_used <= 0 || n_expert <= 0 || max_entries <= 0) {
        return 0;
    }
    const int32_t skip = n_skip_prefix > 0 ? n_skip_prefix : 0;
    const int32_t guar = n_guaranteed > 0 ? n_guaranteed : 1;
    int32_t n_uniq = 0;
    uint8_t in_guar[GGML_MOE_OG_MAX_IDS] = {};
    for (int32_t i = 0; i < n_ids; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= n_expert) {
            continue;
        }
        const int32_t r = i / n_used;
        const bool row_is_guar = (r >= skip && r < skip + guar);
        const uint64_t rbit = r < 64 ? (1ULL << r) : 0ULL;
        int32_t idx = -1;
        for (int32_t j = 0; j < n_uniq; ++j) {
            if (out_entries[j].expert == e) {
                idx = j;
                break;
            }
        }
        if (idx < 0) {
            if (n_uniq >= max_entries) {
                continue;
            }
            idx = n_uniq++;
            out_entries[idx].expert    = e;
            out_entries[idx].first_row = r;
            out_entries[idx].row_count = 1;
            out_entries[idx].row_mask  = rbit;
            out_entries[idx].action    = LLAMA_MOE_OG_VA_STAGE_SPEC;
            if (idx < GGML_MOE_OG_MAX_IDS) {
                in_guar[idx] = row_is_guar ? 1 : 0;
            }
        } else {
            if (r < out_entries[idx].first_row) {
                out_entries[idx].first_row = r;
            }
            if (rbit != 0ULL && (out_entries[idx].row_mask & rbit) == 0ULL) {
                out_entries[idx].row_mask  |= rbit;
                out_entries[idx].row_count += 1;
            }
            if (row_is_guar && idx < GGML_MOE_OG_MAX_IDS) {
                in_guar[idx] = 1;
            }
        }
    }
    for (int32_t j = 0; j < n_uniq; ++j) {
        llama_moe_og_verify_entry & ent = out_entries[j];
        const bool resident = slot_map_row != nullptr && slot_map_row[ent.expert] >= 0 && slot_map_row[ent.expert] < n_slots;
        const bool guaranteed = (j < GGML_MOE_OG_MAX_IDS) ? (in_guar[j] != 0) : (ent.first_row >= skip && ent.first_row < skip + guar);
        if (resident) {
            ent.action = guaranteed ? LLAMA_MOE_OG_VA_HIT_GUAR : LLAMA_MOE_OG_VA_HIT_SPEC;
        } else if (guaranteed) {
            ent.action = LLAMA_MOE_OG_VA_ADMIT_GUAR;
        } else {
            // B5/B6: prefix-only [0..skip) and speculative-only [skip+guar..n_rows) misses NEVER permanently admit during verify/replay.
            ent.action = LLAMA_MOE_OG_VA_STAGE_SPEC;
        }
    }
    return n_uniq;
}

void llama_moe_og_exact_log_summary(const ggml_moe_og_exact_stats * stats) {
    if (stats == nullptr) {
        return;
    }
    const uint64_t layers = stats->layers_begun;
    if (layers == 0 && stats->misses == 0 && stats->errors == 0) {
        return;
    }
    const uint64_t total_routes  = stats->cache_hits + stats->misses;
    const double   hit_pct       = total_routes ? 100.0 * (double) stats->cache_hits / (double) total_routes : 0.0;
    const double   exact_cov_pct = stats->misses ? 100.0 * (double) stats->exact_hits / (double) stats->misses : 100.0;
    const double   mib           = (double) stats->copied_bytes / 1048576.0;
    const double   bytes_per_m   = stats->misses ? (double) stats->copied_bytes / (double) stats->misses : 0.0;
    const uint64_t miss_layers   = stats->layers_with_miss;
    const double   hidden_pct    = miss_layers ? 100.0 * (double) stats->ready_before_wait / (double) miss_layers : 100.0;
    const uint64_t up_tot        = stats->up_ready_before_wait + stats->up_waited_layers;
    const double   up_hidden_pct = up_tot ? 100.0 * (double) stats->up_ready_before_wait / (double) up_tot : 0.0;
    const double   avg_plan_us   = miss_layers ? ((double) stats->plan_wait_ns / (double) miss_layers) / 1000.0 : 0.0;
    const double   avg_copy_us   = miss_layers ? ((double) stats->copy_ns / (double) miss_layers) / 1000.0 : 0.0;
    const double   avg_win_us    = layers ? ((double) stats->overlap_window_ns / (double) layers) / 1000.0 : 0.0;
    const double   avg_stall_us  = miss_layers ? ((double) stats->wait_stall_ns / (double) miss_layers) / 1000.0 : 0.0;
    const double   avg_ustall_us = up_tot ? ((double) stats->up_wait_stall_ns / (double) up_tot) / 1000.0 : 0.0;
    const double   eff_gbps      = stats->copy_ns ? ((double) stats->copied_bytes / (double) stats->copy_ns) : 0.0;

    LLAMA_LOG_WARN("llama_moe_og_exact: [NANO-EXACT-PF] layers=%llu (all_hit=%llu, miss_layers=%llu) "
            "cache_hits=%llu/%llu (%.2f%%) misses=%llu exact_hits=%llu/%llu (%.1f%%) still_missing=%llu "
            "copied_experts=%llu copied_descs=%llu copied_bytes=%llu (%.1f MiB, %.0f B/miss) "
            "hidden_layers=%llu/%llu (%.1f%% ready_before_wait, waited=%llu) "
            "up_hidden=%llu/%llu (%.1f%%) "
            "avg_us(window=%.1f, plan=%.1f, copy=%.1f, stall=%.1f, up_stall=%.1f, eff=%.1f GB/s) errors=%llu\n",
            (unsigned long long) layers,
            (unsigned long long) stats->layers_all_hit,
            (unsigned long long) miss_layers,
            (unsigned long long) stats->cache_hits,
            (unsigned long long) total_routes,
            hit_pct,
            (unsigned long long) stats->misses,
            (unsigned long long) stats->exact_hits,
            (unsigned long long) stats->misses,
            exact_cov_pct,
            (unsigned long long) stats->still_missing,
            (unsigned long long) stats->copied_experts,
            (unsigned long long) stats->copied_descs,
            (unsigned long long) stats->copied_bytes,
            mib,
            bytes_per_m,
            (unsigned long long) stats->ready_before_wait,
            (unsigned long long) miss_layers,
            hidden_pct,
            (unsigned long long) stats->waited_layers,
            (unsigned long long) stats->up_ready_before_wait,
            (unsigned long long) up_tot,
            up_hidden_pct,
            avg_win_us,
            avg_plan_us,
            avg_copy_us,
            avg_stall_us,
            avg_ustall_us,
            eff_gbps,
            (unsigned long long) stats->errors);
}

void llama_moe_og_verify_log_summary(const llama_moe_og_verify_stats & stats) {
    const uint64_t unsup_total = stats.unsupported_width + stats.unsupported_vstage +
            stats.unsupported_other + stats.unsupported_graph;
    if (stats.lookups == 0 && unsup_total == 0) {
        return;
    }
    const uint64_t total_hits   = stats.hits_guar + stats.hits_spec;
    const uint64_t total_misses = stats.admit_guar + stats.staged_spec + stats.stage_overflow;
    const uint64_t total_uniq   = total_hits + total_misses;
    const double   hit_pct      = total_uniq ? 100.0 * (double) total_hits / (double) total_uniq : 0.0;
    const double   staged_pct   = total_misses ? 100.0 * (double) stats.staged_spec / (double) total_misses : 0.0;
    const double   avg_rows     = stats.lookups ? (double) stats.total_rows / (double) stats.lookups : 0.0;
    const double   mib          = (double) stats.copied_bytes / 1048576.0;
    const double   rec_mib      = (double) stats.reconciled_bytes / 1048576.0;
    LLAMA_LOG_WARN("llama_moe_og_exact: [NANO-EXACT-PF-VERIFY] lookups=%llu replay_lookups=%llu avg_rows=%.2f "
            "commits=%llu (accepted_rows=%llu rejected_rows=%llu) "
            "uniq_hits=%llu/%llu (%.2f%%, guar=%llu spec=%llu) "
            "misses=%llu (admit_guar=%llu staged_spec=%llu [%.1f%%] overflow=%llu) "
            "copied_bytes=%llu (%.1f MiB) reconciled=%llu (%.1f MiB) "
            "unsupported_fallback=%llu (width=%llu vstage=%llu graph=%llu other=%llu)\n",
            (unsigned long long) stats.lookups,
            (unsigned long long) stats.replay_lookups,
            avg_rows,
            (unsigned long long) stats.committed_rounds,
            (unsigned long long) stats.committed_rows,
            (unsigned long long) stats.rejected_rows,
            (unsigned long long) total_hits,
            (unsigned long long) total_uniq,
            hit_pct,
            (unsigned long long) stats.hits_guar,
            (unsigned long long) stats.hits_spec,
            (unsigned long long) total_misses,
            (unsigned long long) stats.admit_guar,
            (unsigned long long) stats.staged_spec,
            staged_pct,
            (unsigned long long) stats.stage_overflow,
            (unsigned long long) stats.copied_bytes,
            mib,
            (unsigned long long) stats.reconciled_slots,
            rec_mib,
            (unsigned long long) unsup_total,
            (unsigned long long) stats.unsupported_width,
            (unsigned long long) stats.unsupported_vstage,
            (unsigned long long) stats.unsupported_graph,
            (unsigned long long) stats.unsupported_other);
}
