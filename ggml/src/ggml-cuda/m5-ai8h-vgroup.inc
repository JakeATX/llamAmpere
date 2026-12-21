// [M5-RES] AI8H verify group: included at the END of ai8-coop128.cu (it needs that file's anonymous-namespace helpers: the
// rotate+quantize launcher, tile selection, split-K reduce). Not a separate translation unit; the .inc name keeps the CMake
// *.cu glob from compiling it alone.
//
// What it does: 2..8 AI8H matmuls that read ONE f32 activation tensor of 2..8 tokens (Nano: the linear-attention q / k / v / gate of
// a layer, the sparse-attention q / k / v, the MTP and draft-verification widths) share ONE rotate+quantize launch. Each member then
// runs exactly the GEMM (tile, split-K, reduce) that ggml_cuda_ai8_coop128_mul_mat would have run for it alone, on the same
// quantized activations, so every output is bitwise equal to the separate launches. Saves (n - 1) activation-quantize
// launches and the (n - 1) re-reads of the activation per group. At one token the existing grouped T=1 kernel
// (ggml_cuda_ai8a16_group) is used and this path is not.
//
// Off by default: GGML_CUDA_M5_AI8H_VGROUP=1. Not taken when GGML_CUDA_AI8H_A16_DENSE_MAXT / _MAXT would send these widths to the
// FP32-activation dense kernel (the separate launches would not use coop128 either).
//
// UNCOMPILED: written without nvcc access.
#include <cstdio>

namespace {
static std::atomic<int> g_m5_ai8h_vgroup_told[GGML_CUDA_MAX_DEVICES];

static inline int m5_ai8h_dense_max_t() {   // the same rule as a16_env_dense_max_t in ai8a16.cu
    for (const char * name : { "GGML_CUDA_AI8H_A16_DENSE_MAXT", "GGML_CUDA_AI8H_A16_MAXT" }) {
        if (const char * v = std::getenv(name); v && *v) {
            const int n = std::atoi(v);
            return n < 1 ? 1 : (n > 8 ? 8 : n);
        }
    }
    return 1;
}
} // namespace

bool ggml_cuda_m5_ai8h_vgroup_enabled(void) {
    static const bool on = env_flag_on("GGML_CUDA_M5_AI8H_VGROUP", false);
    return on;
}

bool ggml_cuda_ai8_coop128_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n) {
    if (!ggml_cuda_m5_ai8h_vgroup_enabled() || !ggml_cuda_ai8_coop128_enabled() || n < 2 || n > 8) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    const ggml_tensor * src1 = dsts[0]->src[1];
    // rows of K floats at any row stride that is a whole number of floats (the fused residual's read view has one)
    if (!src1 || src1->type != GGML_TYPE_F32 || src1->ne[2] != 1 || src1->ne[3] != 1 || src1->nb[0] != sizeof(float) ||
            src1->nb[1] % sizeof(float) != 0 || src1->nb[1] < (size_t) src1->ne[0] * sizeof(float)) {
        return false;
    }
    const int N = (int) src1->ne[1];
    const int K = (int) src1->ne[0];
    if (N < 2 || N > 8 || N <= m5_ai8h_dense_max_t() || K <= 0 || (K % 128) != 0) {
        return false;
    }
    const size_t expected_nb1 = ggml_row_size(GGML_TYPE_AI8H, K);
    for (int k = 0; k < n; ++k) {
        const ggml_tensor * d = dsts[k];
        const ggml_tensor * w = d->src[0];
        if (!w || d->src[1] != src1 || w->type != GGML_TYPE_AI8H || d->type != GGML_TYPE_F32 ||
                w->ne[0] != K || w->ne[1] <= 0 || (w->ne[1] % 16) != 0 || w->ne[2] != 1 || w->ne[3] != 1 ||
                w->nb[0] != ggml_element_size(w) || w->nb[1] != expected_nb1 ||
                d->ne[0] != w->ne[1] || d->ne[1] != N || d->ne[2] != 1 || d->ne[3] != 1 || !ggml_is_contiguous(d)) {
            return false;
        }
    }

    const int act_span = env_flag_on("GGML_CUDA_AI8H_ACT128", true) ? 128 : 32;
    const int n_scales_row = K / act_span;
    const int N_pad = (N + 127) & ~127;
    const int xs_stride = (N + 3) & ~3;
    ggml_cuda_pool_alloc<int8_t> xq_buf(ctx.pool(), (size_t) N_pad * K);
    ggml_cuda_pool_alloc<float>  xs_buf(ctx.pool(), (size_t) n_scales_row * xs_stride);

    cudaStream_t stream = ctx.stream();
    launch_rot_quant_act(
        (const float *) src1->data, xq_buf.get(), xs_buf.get(), K, (int) src1->ne[1], (int) src1->ne[2], N, xs_stride,
        src1->nb[1] / (int64_t) sizeof(float), src1->nb[2] / (int64_t) sizeof(float), src1->nb[3] / (int64_t) sizeof(float),
        act_span, stream);

    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const int n_units = K >> 7;
    const int sk_ov = env_splitk_override();
    for (int k = 0; k < n; ++k) {
        const ggml_tensor * w = dsts[k]->src[0];
        ggml_tensor * dst = dsts[k];
        const int M = (int) w->ne[1];
        // the tail of ggml_cuda_ai8_coop128_mul_mat, unchanged
        const TileKind tile = select_tile_dense(M, K, N, nsm);
        int bm = 0, bn = 0, warps = 0;
        tile_dims(tile, bm, bn, warps);
        const int base_ctas  = ((M + bm - 1) / bm) * ((N + bn - 1) / bn);
        const int base_warps = base_ctas * warps;
        int split_k = 1;
        if (sk_ov > 0) {
            split_k = std::min(sk_ov, std::max(1, n_units));
        } else if (N <= 128 && n_units >= 8 && base_warps < nsm * 12) {
            const int target_warps = nsm * 12;
            split_k = (target_warps + base_warps - 1) / base_warps;
            split_k = std::min(split_k, std::min(4, std::max(1, n_units / 4)));
            if (split_k < 1) split_k = 1;
        }
        if (split_k > n_units) {
            split_k = std::max(1, n_units);
        }
        ggml_cuda_pool_alloc<float> y_part;
        float * y_target = (float *) dst->data;
        if (split_k > 1) {
            y_part.alloc(ctx.pool(), (size_t) split_k * (size_t) N * M);
            y_target = y_part.get();
        }
        Ai8hIdMap dummy_id = {};
        if (act_span == 128) {
            dispatch_tile_by_kind<128, false>(tile, w->data, xq_buf.get(), xs_buf.get(), y_target,
                    M, K, N, xs_stride, 1, split_k, 0, dummy_id, stream);
        } else {
            dispatch_tile_by_kind<32, false>(tile, w->data, xq_buf.get(), xs_buf.get(), y_target,
                    M, K, N, xs_stride, 1, split_k, 0, dummy_id, stream);
        }
        if (split_k > 1) {
            const int total_f4 = (int) (((size_t) N * M) >> 2);
            k_ai8h_splitk_reduce<<<(total_f4 + 255) / 256, 256, 0, stream>>>(
                y_part.get(), (float *) dst->data, total_f4, split_k);
        }
        g_ai8h_coop_fire[0].fetch_add(1, std::memory_order_relaxed);
    }

    // the launches above were accepted (nothing else is checked after them): count them in THIS context, and print once per device
    CUDA_CHECK(cudaGetLastError());
    ctx.fusion_stats.m5_ai8h_vgroup++;
    const int dev = ctx.device;
    if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES && g_m5_ai8h_vgroup_told[dev].exchange(1, std::memory_order_relaxed) == 0) {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        const bool capturing = cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone;
        fprintf(stderr, "[M5-RES] ENGAGED AI8H verify group on CUDA device %d: %s (%d matmuls share one activation quantize, "
                        "tokens=%d K=%d); GGML_CUDA_M5_AI8H_VGROUP=0 turns it off\n", dev,
                capturing ? "launch recorded into a CUDA graph capture, replays execute it" : "launch accepted", n, N, K);
    }
    return true;
}
