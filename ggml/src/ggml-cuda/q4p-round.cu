#include "q4p-round.cuh"
#include "common.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

bool ggml_cuda_q4p_round_enabled() {
    const char * e = getenv("GGML_CUDA_Q4P_ROUND");
    return e != nullptr && atoi(e) != 0;
}

namespace {

constexpr int Q4P_CHAIN_K_MAX = 64;

struct q4p_chain_sample_match {
    int end_idx = -1;
    int32_t k = 0;
    bool has_row = false;
    bool raw_candidates = false;

    const ggml_tensor * logits = nullptr; // F32 [n_v, 1]
    const ggml_tensor * cand   = nullptr; // I32 [k, 1]
    const ggml_tensor * samp   = nullptr; // F32 [>=3]
    const ggml_tensor * u      = nullptr; // F32 [1]
    const ggml_tensor * id_map = nullptr; // optional I32 [n_v]

    ggml_tensor * id_dst  = nullptr; // I32 [1, 1]
    ggml_tensor * row_dst = nullptr; // optional F32 [2 + 2*k, 1]
};

static bool is_reshape_of(const ggml_tensor * t, const ggml_tensor * base) {
    return t != nullptr && t->op == GGML_OP_RESHAPE && t->src[0] == base;
}

static bool is_view_of(const ggml_tensor * t, const ggml_tensor * base, size_t offs) {
    return t != nullptr && t->op == GGML_OP_VIEW && t->src[0] == base && t->view_offs == offs;
}

static bool is_unary_op(const ggml_tensor * t, ggml_unary_op uop) {
    return t != nullptr && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == uop;
}

static bool is_cast_of(const ggml_tensor * t, const ggml_tensor * src, ggml_type dst_type) {
    return t != nullptr && t->op == GGML_OP_CPY && t->type == dst_type && t->src[0] == src;
}

static bool is_plain_softmax(const ggml_tensor * t) {
    if (t == nullptr || t->op != GGML_OP_SOFT_MAX || t->src[1] != nullptr || t->src[2] != nullptr) {
        return false;
    }
    float scale = 0.0f;
    float max_bias = 0.0f;
    std::memcpy(&scale,    (const float *) t->op_params + 0, sizeof(float));
    std::memcpy(&max_bias, (const float *) t->op_params + 1, sizeof(float));
    return scale == 1.0f && max_bias == 0.0f;
}

static bool is_scale_bias(const ggml_tensor * t, float want_s, float want_b) {
    if (t == nullptr || t->op != GGML_OP_SCALE) {
        return false;
    }
    float s = 0.0f;
    float b = 0.0f;
    std::memcpy(&s, (const float *) t->op_params + 0, sizeof(float));
    std::memcpy(&b, (const float *) t->op_params + 1, sizeof(float));
    return s == want_s && b == want_b;
}

static bool ranges_overlap(const void * a, size_t na, const void * b, size_t nb) {
    if (a == nullptr || b == nullptr || na == 0 || nb == 0) {
        return false;
    }
    const uintptr_t pa = (uintptr_t) a;
    const uintptr_t pb = (uintptr_t) b;
    return pa < pb + nb && pb < pa + na;
}

static bool is_contiguous_1d_or_2d(const ggml_tensor * t) {
    return t != nullptr && ggml_is_contiguous(t) && t->ne[2] == 1 && t->ne[3] == 1;
}

// Match llama_mtp_chain_sample_graph starting at node i (lk_0 = GET_ROWS(reshape(logits), cand)).
static bool match_chain_sample(const ggml_cgraph * cgraph, int i, bool check_ptrs, q4p_chain_sample_match & out) {
    if (cgraph == nullptr || i < 0 || i >= cgraph->n_nodes) {
        return false;
    }

    const ggml_tensor * lk_0 = cgraph->nodes[i];
    if (lk_0 == nullptr || lk_0->op != GGML_OP_GET_ROWS || lk_0->type != GGML_TYPE_F32 ||
            lk_0->ne[0] != 1 || lk_0->ne[1] < 1 || lk_0->ne[1] > Q4P_CHAIN_K_MAX ||
            lk_0->ne[2] != 1 || lk_0->ne[3] != 1 || !ggml_is_contiguous(lk_0)) {
        return false;
    }
    const int32_t k = (int32_t) lk_0->ne[1];

    const ggml_tensor * cand = lk_0->src[1];
    if (cand == nullptr || cand->op != GGML_OP_TOP_K || cand->type != GGML_TYPE_I32 ||
            cand->ne[0] != k || cand->ne[1] != 1 || cand->ne[2] != 1 || cand->ne[3] != 1 ||
            !ggml_is_contiguous(cand)) {
        return false;
    }
    const ggml_tensor * logits_r = lk_0->src[0];
    const ggml_tensor * logits = cand->src[0];
    if (!is_reshape_of(logits_r, logits) || logits == nullptr || logits->type != GGML_TYPE_F32 ||
            logits->ne[0] < k || logits->ne[1] != 1 || logits->ne[2] != 1 || logits->ne[3] != 1 ||
            !ggml_is_contiguous(logits) || logits_r->ne[0] != 1 || logits_r->ne[1] != logits->ne[0]) {
        return false;
    }
    const int64_t n_v = logits->ne[0];

    const int max_scan = std::min(cgraph->n_nodes, i + 72);

    // Find the id = GET_ROWS(ids, pick_i) node and verify every edge backward to lk_0.
    int id_idx = -1;
    ggml_tensor * id_node = nullptr;
    const ggml_tensor * lk = nullptr;
    const ggml_tensor * ls = nullptr;
    const ggml_tensor * ids = nullptr;
    const ggml_tensor * pick = nullptr;
    const ggml_tensor * samp = nullptr;
    const ggml_tensor * u_node = nullptr;
    const ggml_tensor * id_map = nullptr;
    std::unordered_set<const ggml_tensor *> owned_compute;

    for (int j = i + 1; j < max_scan; ++j) {
        ggml_tensor * cand_id = cgraph->nodes[j];
        if (cand_id == nullptr || cand_id->op != GGML_OP_GET_ROWS || cand_id->type != GGML_TYPE_I32 ||
                cand_id->ne[0] != 1 || cand_id->ne[1] != 1 || cand_id->ne[2] != 1 || cand_id->ne[3] != 1 ||
                !ggml_is_contiguous(cand_id)) {
            continue;
        }

        const ggml_tensor * c_ids = cand_id->src[0];
        const ggml_tensor * pick_i = cand_id->src[1];
        if (c_ids == nullptr || pick_i == nullptr || pick_i->op != GGML_OP_RESHAPE) {
            continue;
        }
        const ggml_tensor * pick_i32 = pick_i->src[0];
        if (pick_i32 == nullptr || pick_i32->op != GGML_OP_CPY || pick_i32->type != GGML_TYPE_I32) {
            continue;
        }
        const ggml_tensor * c_pick = pick_i32->src[0];
        if (c_pick == nullptr || c_pick->op != GGML_OP_SUM_ROWS || c_pick->type != GGML_TYPE_F32 ||
                c_pick->ne[0] != 1 || c_pick->ne[1] != 1) {
            continue;
        }
        const ggml_tensor * below = c_pick->src[0];
        if (!is_unary_op(below, GGML_UNARY_OP_STEP)) { continue; }
        const ggml_tensor * cdf_n = below->src[0];
        if (!is_unary_op(cdf_n, GGML_UNARY_OP_NEG)) { continue; }
        const ggml_tensor * cdf_m = cdf_n->src[0];
        if (cdf_m == nullptr || cdf_m->op != GGML_OP_SUB) { continue; }
        const ggml_tensor * cdf = cdf_m->src[0];
        const ggml_tensor * thr = cdf_m->src[1];
        if (cdf == nullptr || cdf->op != GGML_OP_CUMSUM || thr == nullptr || thr->op != GGML_OP_MUL) {
            continue;
        }
        const ggml_tensor * u_2d = thr->src[0];
        const ggml_tensor * tot  = thr->src[1];
        if (u_2d == nullptr || u_2d->op != GGML_OP_RESHAPE || u_2d->src[0] == nullptr ||
                !is_view_of(tot, cdf, (size_t) (k - 1) * sizeof(float)) ||
                tot->ne[0] != 1 || tot->ne[1] != 1) {
            continue;
        }
        const ggml_tensor * c_u = u_2d->src[0];
        if (c_u->type != GGML_TYPE_F32 || c_u->ne[0] != 1 || c_u->ne[1] != 1 || !is_contiguous_1d_or_2d(c_u)) {
            continue;
        }

        const ggml_tensor * pt = cdf->src[0];
        if (!is_plain_softmax(pt)) { continue; }
        const ggml_tensor * lt = pt->src[0];
        if (lt == nullptr || lt->op != GGML_OP_ADD) { continue; }
        const ggml_tensor * ls_t   = lt->src[0];
        const ggml_tensor * mask_v = lt->src[1];
        if (ls_t == nullptr || ls_t->op != GGML_OP_MUL || !is_scale_bias(mask_v, 1e30f, -1e30f)) {
            continue;
        }
        const ggml_tensor * c_ls  = ls_t->src[0];
        const ggml_tensor * inv_t = ls_t->src[1];
        const ggml_tensor * keep  = mask_v->src[0];
        if (c_ls == nullptr || keep == nullptr || keep->op != GGML_OP_MUL) { continue; }

        const ggml_tensor * keep_p = keep->src[0];
        const ggml_tensor * keep_m = keep->src[1];
        if (!is_unary_op(keep_p, GGML_UNARY_OP_STEP) || !is_unary_op(keep_m, GGML_UNARY_OP_STEP)) {
            continue;
        }
        const ggml_tensor * excl_n = keep_p->src[0];
        if (!is_unary_op(excl_n, GGML_UNARY_OP_NEG)) { continue; }
        const ggml_tensor * excl_m = excl_n->src[0];
        if (excl_m == nullptr || excl_m->op != GGML_OP_SUB) { continue; }
        const ggml_tensor * excl  = excl_m->src[0];
        const ggml_tensor * top_p = excl_m->src[1];
        if (excl == nullptr || excl->op != GGML_OP_SUB) { continue; }
        const ggml_tensor * c1 = excl->src[0];
        const ggml_tensor * p1 = excl->src[1];
        if (c1 == nullptr || c1->op != GGML_OP_CUMSUM || c1->src[0] != p1 ||
                !is_plain_softmax(p1) || p1->src[0] != c_ls) {
            continue;
        }

        const ggml_tensor * d1 = keep_m->src[0];
        if (d1 == nullptr || d1->op != GGML_OP_SUB) { continue; }
        const ggml_tensor * d0    = d1->src[0];
        const ggml_tensor * lminp = d1->src[1];
        if (d0 == nullptr || d0->op != GGML_OP_SUB || d0->src[0] != c_ls) { continue; }
        const ggml_tensor * l0 = d0->src[1];
        if (!is_view_of(l0, c_ls, 0) || l0->ne[0] != 1 || l0->ne[1] != 1) { continue; }

        if (inv_t == nullptr || inv_t->op != GGML_OP_VIEW || inv_t->view_offs != 0 || inv_t->ne[0] != 1) {
            continue;
        }
        const ggml_tensor * c_samp = inv_t->src[0];
        if (c_samp == nullptr || c_samp->type != GGML_TYPE_F32 || c_samp->ne[0] < 3 ||
                !is_contiguous_1d_or_2d(c_samp) ||
                !is_view_of(top_p, c_samp, 1 * sizeof(float)) || top_p->ne[0] != 1 ||
                !is_view_of(lminp, c_samp, 2 * sizeof(float)) || lminp->ne[0] != 1) {
            continue;
        }

        // Verify ls -> ls_0 -> lk_r -> lk -> lk_0 and ord = argsort(lk, DESC).
        if (c_ls->op != GGML_OP_RESHAPE || c_ls->ne[0] != k || c_ls->ne[1] != 1) { continue; }
        const ggml_tensor * ls_0 = c_ls->src[0];
        if (ls_0 == nullptr || ls_0->op != GGML_OP_GET_ROWS || ls_0->ne[0] != 1 || ls_0->ne[1] != k) {
            continue;
        }
        const ggml_tensor * lk_r = ls_0->src[0];
        const ggml_tensor * ord  = ls_0->src[1];
        if (lk_r == nullptr || lk_r->op != GGML_OP_RESHAPE || ord == nullptr ||
                ord->op != GGML_OP_ARGSORT || ord->op_params[0] != GGML_SORT_ORDER_DESC) {
            continue;
        }
        const ggml_tensor * c_lk = lk_r->src[0];
        if (!is_reshape_of(c_lk, lk_0) || ord->src[0] != c_lk || c_lk->ne[0] != k || c_lk->ne[1] != 1) {
            continue;
        }

        // Verify ids (either pos directly or mapped through id_map).
        const ggml_tensor * pos = nullptr;
        const ggml_tensor * c_id_map = nullptr;
        if (c_ids->op == GGML_OP_GET_ROWS && c_ids->src[1] == ord && is_reshape_of(c_ids->src[0], cand)) {
            pos = c_ids;
        } else if (c_ids->op == GGML_OP_GET_ROWS && c_ids->type == GGML_TYPE_I32 &&
                c_ids->ne[0] == 1 && c_ids->ne[1] == k &&
                c_ids->src[0] != nullptr && c_ids->src[0]->op == GGML_OP_RESHAPE &&
                c_ids->src[1] != nullptr && c_ids->src[1]->op == GGML_OP_RESHAPE) {
            c_id_map = c_ids->src[0]->src[0];
            pos = c_ids->src[1]->src[0];
            if (c_id_map == nullptr || c_id_map->type != GGML_TYPE_I32 ||
                    c_id_map->ne[0] != n_v || c_id_map->ne[1] != 1 || !is_contiguous_1d_or_2d(c_id_map) ||
                    pos == nullptr || pos->op != GGML_OP_GET_ROWS || pos->src[1] != ord ||
                    !is_reshape_of(pos->src[0], cand)) {
                continue;
            }
        } else {
            continue;
        }

        id_idx  = j;
        id_node = cand_id;
        lk      = c_lk;
        ls      = c_ls;
        ids     = c_ids;
        pick    = c_pick;
        samp    = c_samp;
        u_node  = c_u;
        id_map  = c_id_map;

        owned_compute = {
            lk_0, ord, ls_0, pos, c_ids,
            p1, c1, excl, excl_m, excl_n, keep_p,
            d0, d1, keep_m, keep, ls_t, mask_v, lt,
            pt, cdf, thr, cdf_m, cdf_n, below, c_pick, pick_i32, cand_id
        };
        break;
    }

    if (id_idx < 0) {
        return false;
    }

    // Check for the optional trailing row = CONCAT(head, tail) immediately after id.
    int end_idx = id_idx;
    ggml_tensor * row_node = nullptr;
    bool raw_candidates = false;
    for (int j = id_idx + 1; j < max_scan; ++j) {
        ggml_tensor * cand_row = cgraph->nodes[j];
        if (cand_row == nullptr || cand_row->op != GGML_OP_CONCAT || cand_row->type != GGML_TYPE_F32 ||
                cand_row->op_params[0] != 0 || cand_row->ne[0] != 2 + 2 * k || cand_row->ne[1] != 1 ||
                cand_row->ne[2] != 1 || cand_row->ne[3] != 1 || !ggml_is_contiguous(cand_row)) {
            continue;
        }
        const ggml_tensor * head = cand_row->src[0];
        const ggml_tensor * tail = cand_row->src[1];
        if (head == nullptr || head->op != GGML_OP_CONCAT || head->op_params[0] != 0 ||
                !is_cast_of(head->src[0], id_node, GGML_TYPE_F32) || head->src[1] != pick ||
                tail == nullptr || tail->op != GGML_OP_CONCAT || tail->op_params[0] != 0) {
            continue;
        }
        const ggml_tensor * idsf = tail->src[0];
        const ggml_tensor * lg_pay = tail->src[1];
        bool c_raw = false;
        if (lg_pay == lk) {
            c_raw = true;
        } else if (lg_pay == ls) {
            c_raw = false;
        } else {
            continue;
        }
        if (idsf == nullptr || idsf->op != GGML_OP_RESHAPE || idsf->ne[0] != k || idsf->ne[1] != 1) {
            continue;
        }
        const ggml_tensor * idsf_0 = idsf->src[0];
        if (idsf_0 == nullptr || idsf_0->op != GGML_OP_CPY || idsf_0->type != GGML_TYPE_F32) {
            continue;
        }
        const ggml_tensor * payload_ids = idsf_0->src[0];
        bool payload_ok = false;
        const ggml_tensor * extra_payload_op = nullptr;
        if (c_raw) {
            if (id_map == nullptr) {
                payload_ok = (payload_ids == cand);
            } else if (payload_ids != nullptr && payload_ids->op == GGML_OP_GET_ROWS &&
                    payload_ids->type == GGML_TYPE_I32 && payload_ids->ne[0] == 1 && payload_ids->ne[1] == k &&
                    is_reshape_of(payload_ids->src[0], id_map) && is_reshape_of(payload_ids->src[1], cand)) {
                payload_ok = true;
                extra_payload_op = payload_ids;
            }
        } else {
            payload_ok = (payload_ids == ids);
        }
        if (!payload_ok) {
            continue;
        }

        end_idx = j;
        row_node = cand_row;
        raw_candidates = c_raw;
        owned_compute.insert(head->src[0]); // id_f
        owned_compute.insert(head);
        owned_compute.insert(idsf_0);
        owned_compute.insert(tail);
        owned_compute.insert(cand_row);
        if (extra_payload_op != nullptr) {
            owned_compute.insert(extra_payload_op);
        }
        break;
    }

    // Verify contiguity: every non-view compute node in [i, end_idx] must belong to owned_compute,
    // and every owned compute node must lie within [i, end_idx].
    size_t n_owned_seen = 0;
    for (int m = i; m <= end_idx; ++m) {
        const ggml_tensor * t = cgraph->nodes[m];
        if (t == nullptr || t->op == GGML_OP_NONE || (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE)) {
            continue;
        }
        if (owned_compute.count(t) == 0) {
            return false;
        }
        ++n_owned_seen;
    }
    if (n_owned_seen != owned_compute.size()) {
        return false;
    }

    // Verify no non-output owned compute node (or view of one) is consumed outside [i, end_idx]
    // or marked GGML_TENSOR_FLAG_OUTPUT.
    auto is_exposed_output = [&](const ggml_tensor * t) {
        return t == id_node || (row_node != nullptr && t == row_node);
    };
    auto base_tensor = [](const ggml_tensor * t) {
        while (t != nullptr && t->view_src != nullptr) {
            t = t->view_src;
        }
        return t;
    };

    std::unordered_map<const ggml_tensor *, int> internal_uses;
    for (int m = i; m <= end_idx; ++m) {
        const ggml_tensor * t = cgraph->nodes[m];
        if (t == nullptr) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s] != nullptr) {
                ++internal_uses[t->src[s]];
            }
        }
    }

    const bool has_use_counts = (cgraph->use_counts != nullptr && cgraph->visited_hash_set.size > 0);
    for (int m = i; m <= end_idx; ++m) {
        const ggml_tensor * t = cgraph->nodes[m];
        if (t == nullptr || t->op == GGML_OP_NONE) {
            continue;
        }
        const ggml_tensor * base = base_tensor(t);
        if (owned_compute.count(base) == 0 || is_exposed_output(base)) {
            continue;
        }
        if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return false;
        }
        if (has_use_counts) {
            const size_t pos_h = ggml_hash_find(&cgraph->visited_hash_set, t);
            if (pos_h == GGML_HASHSET_FULL || !ggml_bitset_get(cgraph->visited_hash_set.used, pos_h)) {
                return false;
            }
            const int total = cgraph->use_counts[pos_h];
            const auto it = internal_uses.find(t);
            const int intern = (it != internal_uses.end()) ? it->second : 0;
            if (total != intern) {
                return false;
            }
        }
    }
    if (!has_use_counts) {
        for (int m = end_idx + 1; m < cgraph->n_nodes; ++m) {
            const ggml_tensor * t = cgraph->nodes[m];
            if (t == nullptr) {
                continue;
            }
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = t->src[s];
                if (src == nullptr) {
                    continue;
                }
                const ggml_tensor * base = base_tensor(src);
                if (owned_compute.count(base) != 0 && !is_exposed_output(base)) {
                    return false;
                }
            }
        }
    }

    if (check_ptrs) {
        if (!logits->data || !cand->data || !samp->data || !u_node->data || !id_node->data ||
                (id_map && !id_map->data) || (row_node && !row_node->data)) {
            return false;
        }
        struct ptr_range { const void * ptr; size_t bytes; };
        const ptr_range inputs[] = {
            { logits->data, ggml_nbytes(logits) },
            { cand->data,   ggml_nbytes(cand) },
            { samp->data,   ggml_nbytes(samp) },
            { u_node->data, ggml_nbytes(u_node) },
            { id_map ? id_map->data : nullptr, id_map ? ggml_nbytes(id_map) : 0 },
        };
        const size_t id_bytes  = ggml_nbytes(id_node);
        const size_t row_bytes = row_node ? ggml_nbytes(row_node) : 0;
        for (const auto & in : inputs) {
            if (ranges_overlap(in.ptr, in.bytes, id_node->data, id_bytes)) {
                return false;
            }
            if (row_node && ranges_overlap(in.ptr, in.bytes, row_node->data, row_bytes)) {
                return false;
            }
        }
        if (row_node && ranges_overlap(id_node->data, id_bytes, row_node->data, row_bytes)) {
            return false;
        }
    }

    out.end_idx        = end_idx;
    out.k              = k;
    out.has_row        = (row_node != nullptr);
    out.raw_candidates = raw_candidates;
    out.logits         = logits;
    out.cand           = cand;
    out.samp           = samp;
    out.u              = u_node;
    out.id_map         = id_map;
    out.id_dst         = id_node;
    out.row_dst        = row_node;
    return true;
}

static __device__ __forceinline__ uint32_t f32_radix_key(float x) {
    const uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Single-warp (32-thread) fused implementation of llama_mtp_chain_sample_graph for 1 <= k <= 64.
static __global__ void __launch_bounds__(32, 1) q4p_mtp_chain_sample_kernel(
        const float   * __restrict__ logits,
        const int32_t * __restrict__ cand,
        const float   * __restrict__ samp,
        const float   * __restrict__ u_ptr,
        const int32_t * __restrict__ id_map,
        int32_t       * __restrict__ id_dst,
        float         * __restrict__ row_dst,
        const int32_t                k,
        const bool                   raw_candidates) {
    __shared__ float    s_lk[Q4P_CHAIN_K_MAX];
    __shared__ int32_t  s_cand[Q4P_CHAIN_K_MAX];
    __shared__ uint32_t s_key[Q4P_CHAIN_K_MAX];
    __shared__ float    s_ls[Q4P_CHAIN_K_MAX];
    __shared__ int32_t  s_pos[Q4P_CHAIN_K_MAX];
    __shared__ float    s_p1[Q4P_CHAIN_K_MAX];
    __shared__ float    s_lt[Q4P_CHAIN_K_MAX];
    __shared__ float    s_e2[Q4P_CHAIN_K_MAX];

    const int tid = (int) threadIdx.x;

    // 1. Gather top-k logits.
    for (int j = tid; j < k; j += 32) {
        const int32_t c = cand[j];
        const float v = logits[c];
        s_cand[j] = c;
        s_lk[j]   = v;
        s_key[j]  = f32_radix_key(v);
    }
    __syncwarp();

    // 2. Stable descending sort matching CUB radix sort (higher key first; ties preserve original index).
    for (int j = tid; j < k; j += 32) {
        const uint32_t kj = s_key[j];
        int rank = 0;
        for (int m = 0; m < k; ++m) {
            const uint32_t km = s_key[m];
            if (km > kj || (km == kj && m < j)) {
                ++rank;
            }
        }
        s_ls[rank]  = s_lk[j];
        s_pos[rank] = s_cand[j];
    }
    __syncwarp();

    // 3. Softmax #1 (temperature 1), top_p + min_p mask, temperature scaling, softmax #2, CDF, inverse CDF pick.
    if (tid == 0) {
        const float inv_t = samp[0];
        const float top_p = samp[1];
        const float lminp = samp[2];
        const float u_val = u_ptr[0];

        float max_l = s_ls[0];
        for (int j = 1; j < k; ++j) {
            if (s_ls[j] > max_l) {
                max_l = s_ls[j];
            }
        }
        float sum1 = 0.0f;
        for (int j = 0; j < k; ++j) {
            const float e = expf(s_ls[j] - max_l);
            s_p1[j] = e;
            sum1 += e;
        }
        const float inv_sum1 = 1.0f / sum1;
        const float l0 = s_ls[0];

        float cum1 = 0.0f;
        float max_lt = 0.0f;
        for (int j = 0; j < k; ++j) {
            const float pj = s_p1[j] * inv_sum1;
            cum1 += pj;
            const float excl = cum1 - pj;
            const float keep_p = (-(excl - top_p) > 0.0f) ? 1.0f : 0.0f;
            const float keep_m = (((s_ls[j] - l0) - lminp) > 0.0f) ? 1.0f : 0.0f;
            const float keep = keep_p * keep_m;
            const float lt_j = s_ls[j] * inv_t + (1e30f * keep - 1e30f);
            s_lt[j] = lt_j;
            if (j == 0 || lt_j > max_lt) {
                max_lt = lt_j;
            }
        }

        float sum2 = 0.0f;
        for (int j = 0; j < k; ++j) {
            const float e = expf(s_lt[j] - max_lt);
            s_e2[j] = e;
            sum2 += e;
        }
        const float inv_sum2 = 1.0f / sum2;

        float cdf = 0.0f;
        for (int j = 0; j < k; ++j) {
            cdf += s_e2[j] * inv_sum2;
            s_p1[j] = cdf; // reuse s_p1 for cdf
        }
        const float thr = u_val * s_p1[k - 1];
        int pick = 0;
        for (int j = 0; j < k; ++j) {
            if (-(s_p1[j] - thr) > 0.0f) {
                ++pick;
            }
        }
        const int pick_clamped = pick < 0 ? 0 : (pick >= k ? k - 1 : pick);
        const int32_t drawn_pos = s_pos[pick_clamped];
        const int32_t drawn_id  = id_map != nullptr ? id_map[drawn_pos] : drawn_pos;

        id_dst[0] = drawn_id;
        if (row_dst != nullptr) {
            row_dst[0] = (float) drawn_id;
            row_dst[1] = (float) pick;
        }
    }
    __syncwarp();

    // 4. Write candidate ID and logit payload in parallel when row_dst is present.
    if (row_dst != nullptr) {
        for (int j = tid; j < k; j += 32) {
            const int32_t p = raw_candidates ? s_cand[j] : s_pos[j];
            const int32_t pid = id_map != nullptr ? id_map[p] : p;
            row_dst[2 + j]     = (float) pid;
            row_dst[2 + k + j] = raw_candidates ? s_lk[j] : s_ls[j];
        }
    }
}

} // namespace

void ggml_cuda_q4p_round_chain_sample_optimize(
        ggml_cgraph * cgraph,
        ggml_backend_graph_optimize_params * params) {
    if (!ggml_cuda_q4p_round_enabled() || cgraph == nullptr || params == nullptr || params->add_alloc_dep == nullptr) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i] == nullptr || cgraph->nodes[i]->op != GGML_OP_GET_ROWS) {
            continue;
        }
        q4p_chain_sample_match m;
        if (!match_chain_sample(cgraph, i, /*check_ptrs=*/false, m)) {
            continue;
        }
        ggml_tensor * last = cgraph->nodes[m.end_idx];
        auto pin_dep = [&](const ggml_tensor * t) {
            if (t == nullptr) {
                return;
            }
            const ggml_tensor * base = t->view_src ? t->view_src : t;
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(base), last);
        };
        pin_dep(m.logits);
        pin_dep(m.cand);
        pin_dep(m.samp);
        pin_dep(m.u);
        pin_dep(m.id_map);
        if (m.has_row && m.id_dst != last) {
            pin_dep(m.id_dst);
        }
        i = m.end_idx;
    }
}

int ggml_cuda_try_fuse_q4p_round_chain_sample(
        ggml_backend_cuda_context & ctx,
        ggml_cgraph * cgraph,
        int i) {
    if (!ggml_cuda_q4p_round_enabled()) {
        return 0;
    }
    q4p_chain_sample_match m;
    if (!match_chain_sample(cgraph, i, /*check_ptrs=*/true, m)) {
        return 0;
    }

    q4p_mtp_chain_sample_kernel<<<1, 32, 0, ctx.stream()>>>(
        (const float *)   m.logits->data,
        (const int32_t *) m.cand->data,
        (const float *)   m.samp->data,
        (const float *)   m.u->data,
        m.id_map ? (const int32_t *) m.id_map->data : nullptr,
        (int32_t *) m.id_dst->data,
        m.has_row ? (float *) m.row_dst->data : nullptr,
        m.k,
        m.raw_candidates);

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        GGML_LOG_INFO("%s: [Q4P_ROUND] fused MTP chain sampler engaged (k=%d, has_row=%d, raw=%d, id_map=%d, nodes=%d)\n",
                __func__, m.k, (int) m.has_row, (int) m.raw_candidates, (int) (m.id_map != nullptr),
                m.end_idx - i + 1);
    }

    return m.end_idx - i;
}
