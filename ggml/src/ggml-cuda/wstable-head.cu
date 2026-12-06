// Width-stable verify (GGML_CUDA_WSTABLE bit 32): output head (Q8_0, rows > 16384),
// fused BF16 MoE router, plain 2D BF16 controller/gate matmuls, and GGML_OP_LOOP_GATE.

#include "wstable-head.cuh"
#include "wstable.cuh"
#include "nk-dense-tc.cuh"
#include "q8a16.cuh"
#include "fuse-routert.cuh"
#include "mmvf.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <cstring>

static int wstable_nk_mint() {
    static const int v = [] {
        const char * e = getenv("GGML_CUDA_NK_DENSE_TC_MINT");
        if (!e || !*e) {
            return 4;
        }
        char * end = nullptr;
        const long x = strtol(e, &end, 10);
        if (end == e || *end != '\0') {
            return 4;
        }
        return x < 1 ? 1 : x > 8 ? 8 : (int) x;
    }();
    return v;
}

static int wstable_nk_head_path_mode() {
    static const int p = [] {
        const char * e = getenv("GGML_CUDA_NK_DENSE_TC_HEAD_PATH");
        if (!e) {
            return (int) NK_HEAD_PATH_AUTO;
        }
        if (strcmp(e, "tc") == 0) {
            return (int) NK_HEAD_PATH_TC;
        }
        if (strcmp(e, "grid") == 0) {
            return (int) NK_HEAD_PATH_GRID;
        }
        return (int) NK_HEAD_PATH_AUTO;
    }();
    return p;
}

static bool wstable_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) {
        return false;
    }
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t a1 = a0 + ggml_nbytes(a);
    const uintptr_t b0 = (uintptr_t) b->data;
    const uintptr_t b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

static void wstable_slice_2d(const ggml_tensor * src, int64_t off, int64_t len, ggml_tensor & out) {
    out = *src;
    out.ne[1]     = len;
    out.nb[2]     = out.nb[1] * (size_t) len;
    out.nb[3]     = out.nb[2];
    out.data      = (char *) src->data + (size_t) off * src->nb[1];
    out.view_src  = src->view_src ? src->view_src : const_cast<ggml_tensor *>(src);
    out.view_offs = src->view_offs + (size_t) off * src->nb[1];
}

bool ggml_cuda_wstable_head_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor       * dst) {
    if (!ggml_cuda_wstable_has(GGML_CUDA_WSTABLE_HEAD_MISC) || !src0 || !src1 || !dst) {
        return false;
    }
    // Guard 1: verify widths 9..64 only; disjoint from bit 1 (rows <= 16384).
    const int64_t T = src1->ne[1];
    if (T < GGML_CUDA_WSTABLE_MIN_T || T > GGML_CUDA_WSTABLE_MAX_T) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    // Guard 5: plain non-compute weight buffer only.
    if (!src0->buffer || ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    const int64_t ne10  = src0->ne[0];
    const int64_t nrows = src0->ne[1];
    if (nrows <= 16384 || nrows > INT_MAX || ne10 <= 0 || ne10 % QK8_0 != 0 ||
            src0->ne[2] != 1 || src0->ne[3] != 1 ||
            src1->ne[0] != ne10 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            dst->ne[0] != nrows || dst->ne[1] != T || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            src0->nb[0] != ggml_type_size(GGML_TYPE_Q8_0) ||
            src0->nb[1] != (size_t) (ne10 / QK8_0) * sizeof(block_q8_0) ||
            src1->nb[0] != sizeof(float) || src1->nb[1] % 16 != 0 || (uintptr_t) src1->data % 16 != 0 ||
            dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0) {
        return false;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || warp_size != 32) {
        return false;
    }

    // Path A: default width-5 output head kernel (nk-dense-tc, head_grid DP4A / head_tc).
    const bool nk_ok = ggml_cuda_nk_dense_tc_takes_rows(nrows) &&
        ampere_mma_available(cc) &&
        ne10 >= 4 * QK8_0 && ne10 % (4 * QK8_0) == 0 && ne10 / QK8_0 <= INT_MAX / 32 &&
        (uintptr_t) src0->data % 16 == 0;
    if (nk_ok) {
        const int nb   = (int) (ne10 / QK8_0);
        const int mode = wstable_nk_head_path_mode();
        bool path_ok = true;
        if (mode == (int) NK_HEAD_PATH_TC) {
            const int nch = nb / 8;
            // Matches nk_head_tc_try_launch preconditions (nk-dense-tc.cu:1038-1048).
            constexpr size_t nk_head_w_bytes   = (size_t) (8 * 2 * 16 * 68) * 4u;
            constexpr size_t nk_head_x_blk     = 32u * 8u + 4u * 8u;
            const size_t smem_bytes = nk_head_w_bytes + (size_t) (nch * 8) * nk_head_x_blk;
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            const bool capturing = cudaStreamIsCapturing(ctx.stream(), &cap) == cudaSuccess &&
                                   cap != cudaStreamCaptureStatusNone;
            if ((nb % 8) != 0 || nch < 1 || nch > 12 ||
                    smem_bytes > ggml_cuda_info().devices[ctx.device].smpbo || capturing) {
                path_ok = false;
            }
        }
        if (path_ok) {
            const int min_w = std::max(4, wstable_nk_mint());
            ggml_cuda_wstable_plan plan{};
            if (ggml_cuda_wstable_make_plan(T, 8, min_w, plan)) {
                ggml_cuda_wstable_log_once(GGML_CUDA_WSTABLE_HEAD_MISC, "head_nk", T, plan);
                for (int s = 0; s < plan.n; ++s) {
                    ggml_tensor x_s, d_s;
                    wstable_slice_2d(src1, plan.off[s], plan.len[s], x_s);
                    wstable_slice_2d(dst,  plan.off[s], plan.len[s], d_s);
                    const bool launched = ggml_cuda_nk_dense_tc_mul_mat(ctx, src0, &x_s, &d_s);
                    GGML_ASSERT(launched && "wstable head_nk slice refused after pre-check");
                }
                return true;
            }
        }
    }

    // Path B: q8a16 fallback when GGML_CUDA_NK_DENSE_TC=0 or shape declines nk-dense-tc.
    const int q8a16_max = ggml_cuda_q8a16_max_t();
    if (ggml_cuda_q8a16_enabled() && q8a16_max >= 4 && (uintptr_t) src0->data % 2 == 0) {
        ggml_cuda_wstable_plan plan{};
        if (ggml_cuda_wstable_make_plan(T, std::min(8, q8a16_max), 4, plan)) {
            ggml_cuda_wstable_log_once(GGML_CUDA_WSTABLE_HEAD_MISC, "head_q8a16", T, plan);
            for (int s = 0; s < plan.n; ++s) {
                ggml_tensor x_s, d_s;
                wstable_slice_2d(src1, plan.off[s], plan.len[s], x_s);
                wstable_slice_2d(dst,  plan.off[s], plan.len[s], d_s);
                const bool launched = ggml_cuda_q8a16_mul_mat(ctx, src0, &x_s, &d_s);
                GGML_ASSERT(launched && "wstable head_q8a16 slice refused after pre-check");
            }
            return true;
        }
    }

    return false;
}

bool ggml_cuda_wstable_bf16_mm_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor       * dst) {
    if (!ggml_cuda_wstable_has(GGML_CUDA_WSTABLE_HEAD_MISC) || !src0 || !src1 || !dst) {
        return false;
    }
    // Guard 1: verify widths 9..64 only.
    const int64_t T = src1->ne[1];
    if (T < GGML_CUDA_WSTABLE_MIN_T || T > GGML_CUDA_WSTABLE_MAX_T) {
        return false;
    }
    if (src0->type != GGML_TYPE_BF16 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    // Guard 5: plain non-compute weight buffer only.
    if (!src0->buffer || ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    // Guard 3: plain 2D single-batch matrices only.
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            dst->ne[2] != 1 || dst->ne[3] != 1 ||
            src1->ne[0] != src0->ne[0] || dst->ne[0] != src0->ne[1] || dst->ne[1] != T) {
        return false;
    }
    if (src0->ne[0] <= 0 || src0->ne[0] % 2 != 0 ||
            src0->nb[0] != sizeof(nv_bfloat16) || src0->nb[1] % 4 != 0 ||
            src1->nb[0] != sizeof(float) || src1->nb[1] % 8 != 0 || (uintptr_t) src1->data % 8 != 0 ||
            dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0) {
        return false;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    // Reuse mmvf's own 1-column alignment and hardware check; BF16 mmvf accepts 1..8 cols with F32 activations.
    if (!ggml_cuda_should_use_mmvf(src0, cc, warp_size, 1)) {
        return false;
    }

    ggml_cuda_wstable_plan plan{};
    if (!ggml_cuda_wstable_make_plan(T, MMVF_MAX_BATCH_SIZE, 4, plan)) {
        return false;
    }

    ggml_cuda_wstable_log_once(GGML_CUDA_WSTABLE_HEAD_MISC, "bf16_mmvf", T, plan);

    for (int s = 0; s < plan.n; ++s) {
        ggml_tensor x_s, d_s;
        wstable_slice_2d(src1, plan.off[s], plan.len[s], x_s);
        wstable_slice_2d(dst,  plan.off[s], plan.len[s], d_s);
        ggml_cuda_mul_mat_vec_f(ctx, src0, &x_s, nullptr, &d_s);
    }
    return true;
}

bool ggml_cuda_wstable_router_on() {
    return ggml_cuda_wstable_has(GGML_CUDA_WSTABLE_HEAD_MISC);
}

bool ggml_cuda_wstable_router_try(
        ggml_backend_cuda_context &     ctx,
        const ggml_tensor *             w,
        const ggml_tensor *             y,
        ggml_tensor *                   logits,
        ggml_tensor *                   weights,
        ggml_tensor *                   ids,
        const ggml_tensor *             clamp,
        const ggml_tensor *             scale,
        const ggml_tensor *             bias,
        const ggml_cuda_topk_moe_args & args) {
    if (!ggml_cuda_wstable_has(GGML_CUDA_WSTABLE_HEAD_MISC) || !w || !y || !logits || !weights || !ids) {
        return false;
    }
    const int64_t n_rows    = logits->ne[1];
    const int64_t n_experts = logits->ne[0];
    if (ctx.curr_stream_no != 0 || n_rows < GGML_CUDA_WSTABLE_MIN_T || n_rows > GGML_CUDA_WSTABLE_MAX_T ||
            (n_experts != 32 && n_experts != 64 && n_experts != 128)) {
        return false;
    }
    // Slice-safe aliasing: logits may alias ids only with matching base and row stride (row r inside row r);
    // logits must not overlap weights across slices.
    if (wstable_ranges_overlap(logits, weights)) {
        return false;
    }
    if (wstable_ranges_overlap(logits, ids) &&
            (logits->data != ids->data || logits->nb[1] != ids->nb[1])) {
        return false;
    }

    ggml_cuda_wstable_plan plan{};
    if (!ggml_cuda_wstable_make_plan(n_rows, GGML_CUDA_ROUTERT_MAX_ROWS, 4, plan)) {
        return false;
    }

    for (int s = 0; s < plan.n; ++s) {
        const int64_t off = plan.off[s];
        const int64_t len = plan.len[s];

        ggml_tensor y_s, logits_s, weights_s, ids_s;
        wstable_slice_2d(y,      off, len, y_s);
        wstable_slice_2d(logits, off, len, logits_s);
        wstable_slice_2d(ids,    off, len, ids_s);

        weights_s           = *weights;
        weights_s.ne[2]     = len;
        weights_s.nb[3]     = weights_s.nb[2] * (size_t) len;
        weights_s.data      = (char *) weights->data + (size_t) off * weights->nb[2];
        weights_s.view_src  = weights->view_src ? weights->view_src : weights;
        weights_s.view_offs = weights->view_offs + (size_t) off * weights->nb[2];

        const bool ok = ggml_cuda_op_router_t(ctx, w, &y_s, &logits_s, &weights_s, &ids_s, clamp, scale, bias, args);
        if (!ok) {
            // Slot exhaustion can only fail on slice 0 (subsequent slices reuse the same ctx slot).
            GGML_ASSERT(s == 0 && "wstable router slice refused after slice 0");
            return false;
        }
        if (s == 0) {
            ggml_cuda_wstable_log_once(GGML_CUDA_WSTABLE_HEAD_MISC, "router_bf16", n_rows, plan);
        }
    }
    return true;
}

int ggml_cuda_wstable_loop_gate_max_t() {
    return ggml_cuda_wstable_has(GGML_CUDA_WSTABLE_HEAD_MISC) ? GGML_CUDA_WSTABLE_MAX_T : 0;
}
