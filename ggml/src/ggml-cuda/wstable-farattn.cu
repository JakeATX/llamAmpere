// Width-stable verify (GGML_CUDA_WSTABLE bit 16): SJ-KVaRN 4/4 far-attention slicer.
// Slices 9..64-row plain 4/4 nodes into balanced decode launches matching the width-5 path.
// WSTABLEFIX: also the INKKV v2 far node (Inkling full attention: broadcast mask, LSE output in src[9], fused rotation):
// the LSE rows are sliced with the queries, and a fused-rotation node keeps its flag when every slice rotates in-kernel,
// as a <= 8-row node does (fattn.cu tries this before the separate-pass rotation split). Each slice takes the route a
// standalone node of its width takes at this point of the dispatch (opt-in V16 / V78 / W8, else the decode kernel).
// A 9..64-row node it refuses logs the reason once per reason.

#include "wstable-farattn.cuh"
#include "wstable.cuh"
#include "fattn-common.cuh"
#include "fattn-sjkvarn-v16.cuh"
#include "fattn-sjkvarn-v78.cuh"
#include "fattn-sjkvarn-w8.cuh"
#include "fattn-sjkvarn-rot.cuh"
#include "qsa-resident-clock.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>

// Exported in template-instances/fattn-mma-sjkvarn-direct-instance.cu.
bool ggml_cuda_flash_attn_ext_sj_kvarn_direct_supported(const ggml_tensor * dst);
void ggml_cuda_flash_attn_ext_sj_kvarn_direct(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

static bool wstable_farattn_live_env() {
    static const bool on = [] {
        const char * ts = getenv("GGML_SJKVARN_TILE_SKIP");
        if (ts && *ts && atoi(ts) != 0) {
            return true;
        }
        const char * ls = getenv("GGML_SJKVARN_LIVE_STRIPS");
        if (ls && *ls && atoi(ls) > 0) {
            return true;
        }
        const char * lr = getenv("GGML_SJKVARN_LIVE_RECORDS");
        return lr && *lr && atoi(lr) != 0;
    }();
    return on;
}

static int wstable_farattn_fast_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_SJKVARN_FAST");
        if (!e || !*e) {
            return 1;
        }
        const int m = atoi(e);
        return (m >= 0 && m <= 3) ? m : 1;
    }();
    return mode;
}

static bool wstable_farattn_stable_env() {
    static const bool on = [] {
        const char * e = getenv("GGML_SJKVARN_DIRECT_STABLE");
        return e && *e && atoi(e) != 0;
    }();
    return on;
}

static int wstable_farattn_stream_max() {
    static const int v = [] {
        const char * e = getenv("GGML_SJKVARN_DIRECT_STREAM_MAX");
        return e && *e ? atoi(e) : 8;
    }();
    return v;
}

static void wstable_farattn_make_view(
        const ggml_tensor * dst, int64_t r0, int64_t nr,
        ggml_tensor & d_s, ggml_tensor & q_s, ggml_tensor & m_s, ggml_tensor & l_s) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * lse  = ggml_flash_attn_ext_get_lse(dst);

    q_s = *Q;
    q_s.ne[1]     = nr;
    q_s.data      = Q->data ? (char *) Q->data + (size_t) r0 * Q->nb[1] : nullptr;
    q_s.view_src  = Q->view_src ? Q->view_src : const_cast<ggml_tensor *>(Q);
    q_s.view_offs = Q->view_offs + (size_t) r0 * Q->nb[1];

    m_s = *mask;
    m_s.ne[1]     = mask->ne[1] - r0;
    m_s.data      = mask->data ? (char *) mask->data + (size_t) r0 * mask->nb[1] : nullptr;
    m_s.view_src  = mask->view_src ? mask->view_src : const_cast<ggml_tensor *>(mask);
    m_s.view_offs = mask->view_offs + (size_t) r0 * mask->nb[1];

    d_s = *dst;
    d_s.ne[2]     = nr;
    d_s.nb[3]     = d_s.nb[2] * (size_t) nr;
    d_s.data      = dst->data ? (char *) dst->data + (size_t) r0 * dst->nb[2] : nullptr;
    d_s.view_src  = dst->view_src ? dst->view_src : const_cast<ggml_tensor *>(dst);
    d_s.view_offs = dst->view_offs + (size_t) r0 * dst->nb[2];
    d_s.src[0]    = &q_s;
    d_s.src[3]    = &m_s;

    if (lse) { // [n_head, T] F32, contiguous (checked by the caller): rows r0 .. r0 + nr
        l_s = *lse;
        l_s.ne[1]     = nr;
        l_s.nb[2]     = l_s.nb[1] * (size_t) nr;
        l_s.nb[3]     = l_s.nb[2];
        l_s.data      = lse->data ? (char *) lse->data + (size_t) r0 * lse->nb[1] : nullptr;
        l_s.view_src  = lse->view_src ? lse->view_src : const_cast<ggml_tensor *>(lse);
        l_s.view_offs = lse->view_offs + (size_t) r0 * lse->nb[1];
        d_s.src[9]    = &l_s;
    }
}

// A refused 9..64-row node says why, once per reason (gate logs: no far_attn line must come with a reason line).
static bool wstable_farattn_decline(const ggml_tensor * dst, int code, const char * why) {
    static std::atomic<uint32_t> told{0};
    const uint32_t bit = 1u << (code & 31);
    if ((told.fetch_or(bit, std::memory_order_relaxed) & bit) == 0u) {
        const ggml_tensor * mask = dst->src[3];
        GGML_LOG_INFO("WSTABLE far_attn (bit 16): declined: %s (T=%d, op5 %x op7 %d op4 %d, src4 %d src9 %d lse %d, mask %s ne2 %d, rot %d)\n",
            why, (int) dst->src[0]->ne[1], ggml_get_op_params_i32(dst, 5), ggml_get_op_params_i32(dst, 7),
            ggml_get_op_params_i32(dst, 4), dst->src[4] != nullptr, dst->src[9] != nullptr,
            ggml_flash_attn_ext_get_lse(dst) != nullptr, mask ? ggml_type_name(mask->type) : "none",
            mask ? (int) mask->ne[2] : -1, (int) ggml_cuda_fattn_sj_kvarn_rot(dst));
    }
    return false;
}

// The route a standalone node of the slice's width takes after the 9..64-row branches decline (fattn.cu order).
static void wstable_farattn_run_slice(ggml_backend_cuda_context & ctx, ggml_tensor * d_s) {
    if (ggml_cuda_flash_attn_ext_sj_kvarn_v16_supported(d_s)) {
        ggml_cuda_flash_attn_ext_sj_kvarn_v16(ctx, d_s);
    } else if (ggml_cuda_flash_attn_ext_sj_kvarn_v78_supported(d_s)) {
        ggml_cuda_flash_attn_ext_sj_kvarn_v78(ctx, d_s);
    } else if (ggml_cuda_flash_attn_ext_sj_kvarn_w8_supported(d_s)) {
        ggml_cuda_flash_attn_ext_sj_kvarn_w8(ctx, d_s);
    } else {
        ggml_cuda_flash_attn_ext_sj_kvarn_direct(ctx, d_s);
    }
}

bool ggml_cuda_wstable_farattn_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        ggml_cuda_wstable_slice_pred rot_slice_ok) {
    if (!ggml_cuda_wstable_has(GGML_CUDA_WSTABLE_FAR_ATTN) || !dst || dst->src[6] == nullptr || dst->src[0] == nullptr) {
        return false;
    }
    // Guard 1: verify widths 9..64 only (decode and prompt nodes leave silently).
    const int64_t n_q = dst->src[0]->ne[1];
    if (n_q < GGML_CUDA_WSTABLE_MIN_T || n_q > GGML_CUDA_WSTABLE_MAX_T) {
        return false;
    }
    if (dst->ne[2] != n_q) {
        return wstable_farattn_decline(dst, 0, "dst rows != query rows");
    }

    // Guard 4: scalar 4/4 F32 body only; decline low-bit, trellis, turbo4, sinks, kv_rows / V means, LSA block lists /
    // virtual keys, QSA rows / resident / strip bodies, sparse mode, live walks. An LSE output is sliced with the rows.
    if (ggml_get_op_params_i32(dst, 5) != ((4 << 8) | 4) ||
            ggml_get_op_params_i32(dst, 7) != GGML_TYPE_F32) {
        return wstable_farattn_decline(dst, 1, "not a scalar 4/4 F32 body (low-bit / trellis / turbo4)");
    }
    if (ggml_flash_attn_ext_get_lsa_block(dst) > 0 || ggml_get_op_params_i32(dst, 4) > 0) {
        return wstable_farattn_decline(dst, 2, "LSA block list or sparse bound");
    }
    if (dst->src[4] != nullptr) {
        return wstable_farattn_decline(dst, 3, "attention sinks (src[4]): the decode kernel takes none");
    }
    if (dst->src[7] != nullptr || dst->src[8] != nullptr) {
        return wstable_farattn_decline(dst, 4, "QSA selected rows / LSA virtual keys (src[7] / src[8])");
    }
    const ggml_tensor * lse = ggml_flash_attn_ext_get_lse(dst);
    if (dst->src[9] != nullptr && lse == nullptr) {
        return wstable_farattn_decline(dst, 5, "kv_rows / LSA V means in src[9]");
    }
    if (ggml_cuda_fattn_sj_live_records != nullptr || wstable_farattn_live_env()) {
        return wstable_farattn_decline(dst, 6, "live record / strip walk");
    }
    if (dst->src[5] && ((dst->src[5]->buffer &&
            ggml_cuda_qsa_resident_is_buft(ggml_backend_buffer_get_type(dst->src[5]->buffer))) ||
            ggml_cuda_qsa_strip_body(dst->src[5]))) {
        return wstable_farattn_decline(dst, 7, "QSA / LSA resident or strip body");
    }

    // Guard 3: single-sequence nodes only (decline multi-user row groups and ne[3] != 1).
    if (ggml_flash_attn_ext_get_row_groups(dst) != 0u) {
        return wstable_farattn_decline(dst, 8, "multi-user row groups");
    }

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (!K || !V || !mask) {
        return wstable_farattn_decline(dst, 9, "no K / V / mask");
    }
    if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
            Q->ne[0] != 256 || K->ne[0] != 256 || V->ne[0] != 256 ||
            dst->ne[0] != 256 || dst->ne[1] != Q->ne[2] ||
            Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || dst->ne[3] != 1) {
        return wstable_farattn_decline(dst, 10, "shape (needs F32 Q / dst at D 256, ne[3] 1)");
    }
    if (lse && (lse->type != GGML_TYPE_F32 || !ggml_is_contiguous(lse) || lse->ne[0] != Q->ne[2] ||
            lse->ne[1] != n_q || lse->ne[2] != 1 || lse->ne[3] != 1)) {
        return wstable_farattn_decline(dst, 11, "LSE output not a contiguous F32 [n_head, T]");
    }

    // Guard 4: plain F16 mask only (decline packed I32 / prefix I64 / per-head masks).
    if (mask->type != GGML_TYPE_F16 || mask->ne[1] < n_q || mask->ne[2] != 1 || mask->ne[3] != 1) {
        return wstable_farattn_decline(dst, 12, "mask not a plain F16 [n_kv, T] (packed / prefix / per-head)");
    }
    const int32_t n_kv_pad = ggml_get_op_params_i32(dst, 6);
    if (n_kv_pad <= 0 || n_kv_pad % FATTN_KQ_STRIDE != 0 || mask->ne[0] < n_kv_pad) {
        return wstable_farattn_decline(dst, 13, "n_kv padding");
    }
    if (((uintptr_t) mask->data) % 16 != 0 || mask->nb[1] % 16 != 0 || Q->nb[1] % 16 != 0) {
        return wstable_farattn_decline(dst, 14, "mask / Q row alignment");
    }
    if (K->ne[2] <= 0 || Q->ne[2] % K->ne[2] != 0) {
        return wstable_farattn_decline(dst, 15, "GQA ratio");
    }
    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return wstable_farattn_decline(dst, 16, "ALiBi / logit softcap");
    }

    const int stream_max = wstable_farattn_stream_max();
    if (stream_max < 1) {
        return wstable_farattn_decline(dst, 17, "GGML_SJKVARN_DIRECT_STREAM_MAX < 1");
    }
    const int64_t gqa    = Q->ne[2] / K->ne[2];
    const bool    stable = wstable_farattn_stable_env();
    const bool    fast   = !stable && wstable_farattn_fast_mode() != 0;

    // At GQA 6 with FAST mode 1 (or DIRECT_STABLE=1), widths 4..8 share identical 2-CTA/SM
    // occupancy and parallel_blocks, so each slice is bit-identical to width 5.
    int max_w = 8;
    int min_w = 4;
    if (!stable && !(fast && gqa == 6)) {
        max_w = (gqa == 6) ? 5 : 4;
        min_w = 1;
    }
    max_w = std::min(max_w, stream_max);
    if (min_w > max_w) {
        min_w = 1;
    }

    ggml_cuda_wstable_plan plan{};
    if (!ggml_cuda_wstable_make_plan(n_q, max_w, min_w, plan)) {
        return wstable_farattn_decline(dst, 18, "no slice plan");
    }

    // Guard 2: validate every slice before launching the first (no half-taken node). A fused-rotation node is taken
    // only when every slice rotates in-kernel, as a standalone node of that width does (rot_slice_ok = fattn.cu's
    // ggml_cuda_fattn_sj_kvarn_rot_in_kernel); otherwise fattn.cu splits the rotation off and offers the unflagged copy.
    const bool rot = ggml_cuda_fattn_sj_kvarn_rot(dst);
    for (int s = 0; s < plan.n; ++s) {
        ggml_tensor d_s, q_s, m_s, l_s;
        wstable_farattn_make_view(dst, plan.off[s], plan.len[s], d_s, q_s, m_s, l_s);
        if (!ggml_cuda_flash_attn_ext_sj_kvarn_direct_supported(&d_s)) {
            return wstable_farattn_decline(dst, 19, "a slice is refused by the decode kernel");
        }
        if (rot && (rot_slice_ok == nullptr || !rot_slice_ok(ctx, &d_s))) {
            return wstable_farattn_decline(dst, 20, "fused rotation: a slice would not rotate in-kernel (separate passes follow)");
        }
    }

    ggml_cuda_wstable_log_once(GGML_CUDA_WSTABLE_FAR_ATTN, lse ? (rot ? "far_attn lse+rot" : "far_attn lse") :
            (rot ? "far_attn rot" : "far_attn"), n_q, plan);

    for (int s = 0; s < plan.n; ++s) {
        ggml_tensor d_s, q_s, m_s, l_s;
        wstable_farattn_make_view(dst, plan.off[s], plan.len[s], d_s, q_s, m_s, l_s);
        wstable_farattn_run_slice(ctx, &d_s);
    }
    return true;
}
