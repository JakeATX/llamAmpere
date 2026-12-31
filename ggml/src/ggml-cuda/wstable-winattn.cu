#include "wstable-winattn.cuh"
#include "wstable.cuh"
#include "vwide-rows.h"
#include <atomic>
#include "inkattn.cuh"
#include "ggml-inkrel.h"

#include <algorithm>
#include <cstdlib>

// Lowest width bit 8 slices. INKREL nodes with GQA 3 (Inkling window / near): T = 6..8 too. There g*T = 18..24 > 16
// leaves INKATTN for the INKFA prefill kernel (f16 Q / P), so the drafter-width (8) verify and a copy-first (33)
// verify ran different kernels (W-WSTABLE-WIN8). Slicing 6..8 as 3+3 / 4+3 / 4+4 keeps every width 3..64 on INKATTN
// rows16, the kernel the 3..5-row slices of 9..64 use. Other nodes keep 9.
static int64_t wstable_winattn_min_t(bool inkrel, int64_t g) {
    return inkrel && g == 3 ? 16/g + 1 : GGML_CUDA_WSTABLE_MIN_T;
}

static void wstable_winattn_slice_lse(const ggml_tensor * lse, int t0, int tc, ggml_tensor & d_s, ggml_tensor & l_s) {
    l_s = *lse;
    l_s.ne[1]     = tc;
    l_s.nb[2]     = l_s.nb[1] * (size_t) tc;
    l_s.nb[3]     = l_s.nb[2];
    l_s.data      = lse->data ? (char *) lse->data + (size_t) t0 * lse->nb[1] : nullptr;
    l_s.view_src  = lse->view_src ? lse->view_src : const_cast<ggml_tensor *>(lse);
    l_s.view_offs = lse->view_offs + (size_t) t0 * lse->nb[1];
    d_s.src[9]    = &l_s;
}

bool ggml_cuda_wstable_winattn_block_factor(const ggml_tensor * dst) {
    if (!ggml_cuda_wstable_has(GGML_CUDA_WSTABLE_WIN_ATTN) || !dst || !ggml_flash_attn_ext_is_inkrel_factor(dst)) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    if (!Q || !K || K->ne[2] < 1 || Q->ne[2] % K->ne[2] != 0) {
        return false;
    }
    if (Q->ne[1] < wstable_winattn_min_t(true, Q->ne[2] / K->ne[2]) || Q->ne[1] > GGML_CUDA_WSTABLE_MAX_T ||
            Q->ne[3] != 1 || ggml_flash_attn_ext_get_row_groups(dst) != 0u) {
        return false;
    }
    return true;
}

static void wstable_winattn_make_slice(
        const ggml_tensor * dst, int64_t t0, int64_t tc, bool inkrel,
        ggml_tensor & d_s, ggml_tensor & q_s, ggml_tensor & m_s,
        ggml_tensor & tab_s, ggml_tensor & rp_s, ggml_tensor & gate_s) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * mask = dst->src[3];

    q_s = *Q;
    q_s.ne[1]     = tc;
    q_s.data      = Q->data ? (char *) Q->data + (size_t) t0 * Q->nb[1] : nullptr;
    q_s.view_src  = Q->view_src ? Q->view_src : const_cast<ggml_tensor *>(Q);
    q_s.view_offs = Q->view_offs + (size_t) t0 * Q->nb[1];

    m_s = *mask;
    m_s.ne[1]     = tc;
    m_s.data      = mask->data ? (char *) mask->data + (size_t) t0 * mask->nb[1] : nullptr;
    m_s.view_src  = mask->view_src ? mask->view_src : const_cast<ggml_tensor *>(mask);
    m_s.view_offs = mask->view_offs + (size_t) t0 * mask->nb[1];

    d_s = *dst;
    d_s.ne[2]     = tc;
    d_s.data      = dst->data ? (char *) dst->data + (size_t) t0 * dst->nb[2] : nullptr;
    d_s.view_src  = dst->view_src ? dst->view_src : const_cast<ggml_tensor *>(dst);
    d_s.view_offs = dst->view_offs + (size_t) t0 * dst->nb[2];
    d_s.src[0]    = &q_s;
    d_s.src[3]    = &m_s;

    if (inkrel) {
        const ggml_tensor * tab  = ggml_flash_attn_ext_inkrel_table(dst);
        const ggml_tensor * rp   = ggml_flash_attn_ext_inkrel_pos(dst);
        const ggml_tensor * gate = ggml_flash_attn_ext_inkrel_gate(dst);

        tab_s = *tab;
        tab_s.ne[2]     = tc;
        tab_s.nb[3]     = tab_s.nb[2] * (size_t) tc;
        tab_s.data      = tab->data ? (char *) tab->data + (size_t) t0 * tab->nb[2] : nullptr;
        tab_s.view_src  = tab->view_src ? tab->view_src : const_cast<ggml_tensor *>(tab);
        tab_s.view_offs = tab->view_offs + (size_t) t0 * tab->nb[2];
        d_s.src[7]      = &tab_s;

        rp_s = *rp;
        rp_s.ne[1]     = tc;
        rp_s.nb[2]     = rp_s.nb[1] * (size_t) tc;
        rp_s.nb[3]     = rp_s.nb[2];
        rp_s.data      = rp->data ? (char *) rp->data + (size_t) t0 * rp->nb[1] : nullptr;
        rp_s.view_src  = rp->view_src ? rp->view_src : const_cast<ggml_tensor *>(rp);
        rp_s.view_offs = rp->view_offs + (size_t) t0 * rp->nb[1];
        d_s.src[8]     = &rp_s;

        if (gate) {
            gate_s = *gate;
            gate_s.ne[1]     = tc;
            gate_s.nb[2]     = gate_s.nb[1] * (size_t) tc;
            gate_s.nb[3]     = gate_s.nb[2];
            gate_s.data      = gate->data ? (char *) gate->data + (size_t) t0 * gate->nb[1] : nullptr;
            gate_s.view_src  = gate->view_src ? gate->view_src : const_cast<ggml_tensor *>(gate);
            gate_s.view_offs = gate->view_offs + (size_t) t0 * gate->nb[1];
            d_s.src[5]       = &gate_s;
        }
    }
}

// GGML_CUDA_VWIDE_ATTN=1 (default off): a window attention node of 9..32 rows runs as slices on the narrow-batch
// kernels, chosen by type and shape only. Unlike WSTABLE bit 8 it leaves narrower nodes alone and takes nodes with an
// LSE output.
static bool vwide_attn_on() {
    static const bool on = ggml_cuda_vwide_env_on("GGML_CUDA_VWIDE_ATTN");
    return on;
}

bool ggml_cuda_wstable_winattn_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const bool wstable = ggml_cuda_wstable_has(GGML_CUDA_WSTABLE_WIN_ATTN);
    if ((!wstable && !vwide_attn_on()) || !dst) {
        return false;
    }
    const bool vwide = vwide_attn_on() && ggml_cuda_vwide_rows(dst->src[0]->ne[1]);
    if (!wstable && !vwide) {
        return false;
    }
    const bool inkrel = ggml_flash_attn_ext_is_inkrel(dst);
    if (inkrel && ggml_flash_attn_ext_is_inkrel_factor(dst)) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (!Q || !K || !V || !mask) {
        return false;
    }
    const int64_t T = Q->ne[1];
    if (T < 2 || T > GGML_CUDA_WSTABLE_MAX_T || dst->ne[2] != T) {
        return false;
    }
    // Guard 3: single-sequence only; leave multi-user and INKATTN_MU routes alone.
    if (Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || dst->ne[3] != 1 || mask->ne[3] != 1 ||
            ggml_flash_attn_ext_get_row_groups(dst) != 0u) {
        return false;
    }
    static const bool inkattn_mu = [] {
        const char * e = getenv("GGML_CUDA_INKATTN_MU");
        return e != nullptr && *e != '\0' && atoi(e) != 0;
    }();
    if (!inkrel && inkattn_mu) {
        return false;
    }
    // Guard 4: decline LSE, kv_rows, SJ-KVaRN, LSA/QSA, sparse mode, and packed/non-F16 masks.
    if (dst->src[6] != nullptr || dst->src[9] != nullptr ||
            (!vwide && ggml_flash_attn_ext_get_lse(dst) != nullptr) ||
            ggml_flash_attn_ext_get_kv_rows(dst) != nullptr ||
            ggml_flash_attn_ext_get_lsa_block(dst) > 0 ||
            ggml_get_op_params_i32(dst, 4) > 0 ||
            mask->type != GGML_TYPE_F16 || mask->ne[1] < T) {
        return false;
    }
    if (!inkrel && (dst->src[5] != nullptr || dst->src[7] != nullptr || dst->src[8] != nullptr)) {
        return false;
    }
    if (K->ne[2] < 1 || Q->ne[2] < K->ne[2] || Q->ne[2] % K->ne[2] != 0) {
        return false;
    }
    const int g = (int) (Q->ne[2] / K->ne[2]);
    const int64_t t_min = wstable_winattn_min_t(inkrel, g);
    if (g < 1 || g > 16 || T < t_min) {
        return false;
    }
    if (!wstable && !ggml_cuda_vwide_attn_wants(g, T)) {
        return false; // the switch alone leaves a node one decode launch holds where it is
    }
    int max_w = 0;
    int min_w = 0;
    ggml_cuda_vwide_attn_widths(g, max_w, min_w);
    // the LSE output of a slice is the view of its rows: needs the plain [n_head, T] F32 shape
    const ggml_tensor * lse = ggml_flash_attn_ext_get_lse(dst);
    if (lse && (lse->type != GGML_TYPE_F32 || !ggml_is_contiguous(lse) || lse->ne[0] != Q->ne[2] || lse->ne[1] != T ||
            lse->ne[2] != 1 || lse->ne[3] != 1)) {
        return false;
    }

    ggml_cuda_wstable_plan plan{};
    if (!ggml_cuda_wstable_make_plan(T, max_w, min_w, plan, t_min)) {
        return false;
    }

    // Decide for ALL slices via ggml_cuda_inkattn_supported before launching any slice.
    for (int s = 0; s < plan.n; ++s) {
        ggml_tensor d_s, q_s, m_s, tab_s, rp_s, gate_s, lse_s;
        wstable_winattn_make_slice(dst, plan.off[s], plan.len[s], inkrel, d_s, q_s, m_s, tab_s, rp_s, gate_s);
        if (lse) {
            wstable_winattn_slice_lse(lse, plan.off[s], plan.len[s], d_s, lse_s);
        }
        if (!ggml_cuda_inkattn_supported(ctx.device, &d_s)) {
            return false;
        }
    }

    if (vwide) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) {
            GGML_LOG_WARN("[VWIDE_ATTN] engaged: T=%d window attention as %d slices of %d..%d rows (GQA %d, %s, lse %d)\n",
                (int) T, plan.n, plan.len[plan.n - 1], plan.len[0], g, inkrel ? "INKREL" : "plain", lse != nullptr);
        }
    } else {
        ggml_cuda_wstable_log_once(GGML_CUDA_WSTABLE_WIN_ATTN, inkrel ? "win-inkrel" : "win-attn", T, plan);
    }
    for (int s = 0; s < plan.n; ++s) {
        ggml_tensor d_s, q_s, m_s, tab_s, rp_s, gate_s, lse_s;
        wstable_winattn_make_slice(dst, plan.off[s], plan.len[s], inkrel, d_s, q_s, m_s, tab_s, rp_s, gate_s);
        if (lse) {
            wstable_winattn_slice_lse(lse, plan.off[s], plan.len[s], d_s, lse_s);
        }
        const bool ok = ggml_cuda_inkattn_try(ctx, &d_s);
        GGML_ASSERT(ok && "wstable win-attn: slice declined after pre-validation");
    }
    return true;
}
