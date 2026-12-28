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
// [AI8H-KVF] GGML_CUDA_AI8H_KV_FUSE=1|2 (off in code; the muse-glimmer row of common/arch-defaults.cpp sets it): the members run
// as ONE segmented k_ai8h_coop launch (each member keeps its own tile count and split-K slices, the ones
// ggml_cuda_ai8_coop128_mul_mat picks, so every partial sum is the separate launch's) on the shared quantized activation (the
// ACT_SHARE cache when it is on). =1 sums the split-K slices of all members in one reduce launch, =2 sums them in the kernel
// (last CTA per tile, the same order), so a K + V pair costs one launch instead of four. Bitwise equal to the separate launches.
#include <cstdio>
#include <map>
#include <mutex>

#include "ctx-release.cuh"

namespace {
static std::atomic<int> g_m5_ai8h_vgroup_told[GGML_CUDA_MAX_DEVICES];
static std::atomic<int> g_ai8h_kvf_told[GGML_CUDA_MAX_DEVICES];

static int ai8h_kvf_mode() {
    static const int v = [] {
        const char * e = std::getenv("GGML_CUDA_AI8H_KV_FUSE");
        if (e && *e) {
            const int m = std::atoi(e);
            return m < 0 ? 0 : (m > 2 ? 2 : m);
        }
        return ggml_defaults_legacy() ? 0 : 1;
    }();
    return v;
}

// split-K arrival counters for the in-kernel reduce (mode 2), one buffer per backend context (its stream 0 only), handed out
// in ranges; every launch leaves its counters at 0. Freed with the context: a captured CUDA graph keeps pointing at them.
struct ai8h_kvf_ctr_state {
    int * ptr    = nullptr;
    int   cap    = 0;
    int   cursor = 0;
};
static std::mutex                                                     g_ai8h_kvf_mu;
static std::map<const ggml_backend_cuda_context *, ai8h_kvf_ctr_state> & g_ai8h_kvf_ctr = *new std::map<const ggml_backend_cuda_context *, ai8h_kvf_ctr_state>; // never destroyed, see ctx-release.cuh

static void ai8h_kvf_ctx_free(const void * ctx) {
    std::lock_guard<std::mutex> lock(g_ai8h_kvf_mu);
    const auto it = g_ai8h_kvf_ctr.find(static_cast<const ggml_backend_cuda_context *>(ctx));
    if (it != g_ai8h_kvf_ctr.end()) {
        cudaFree(it->second.ptr);
        g_ai8h_kvf_ctr.erase(it);
    }
}
static const ggml_cuda_ctx_release g_ai8h_kvf_release(ai8h_kvf_ctx_free);

static int * ai8h_kvf_counters(ggml_backend_cuda_context & ctx, int need) {
    std::lock_guard<std::mutex> lock(g_ai8h_kvf_mu);
    ai8h_kvf_ctr_state & st = g_ai8h_kvf_ctr[&ctx];
    if (st.ptr == nullptr) {
        const int cap = 1 << 16;
        if (ggml_cuda_device_malloc((void **) &st.ptr, (size_t) cap * sizeof(int), ctx.device) != cudaSuccess) {
            (void) cudaGetLastError();
            st.ptr = nullptr;
            return nullptr;
        }
        CUDA_CHECK(cudaMemsetAsync(st.ptr, 0, (size_t) cap * sizeof(int), ctx.stream()));
        st.cap = cap;
    }
    if (need > st.cap) {
        return nullptr;
    }
    if (st.cursor + need > st.cap) {
        st.cursor = 0;
    }
    int * p = st.ptr + st.cursor;
    st.cursor += need;
    return p;
}

template <int ACT_SPAN, int SEG>
static void ai8h_launch_seg_32x16(const int8_t * xq, const float * xs, int K, int N, int xs_stride, const Ai8hSegs & segs,
                                  cudaStream_t stream) {
    constexpr int BM = 32, BN = 16, WM = 2, WN = 1, MIN_CTAS = 4;
    constexpr size_t SMEM_BYTES = 2 * ((size_t) (BM / 16) * sizeof(Ai8hSmemUnit) + (size_t) BN * 128);
    auto * fn = k_ai8h_coop<BM, BN, WM, WN, ACT_SPAN, false, MIN_CTAS, SEG>;
    static std::atomic<uint32_t> smem_configured_mask{0};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    const uint32_t bit = 1u << (dev & 31);
    if ((smem_configured_mask.load(std::memory_order_acquire) & bit) == 0u) {
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        smem_configured_mask.fetch_or(bit, std::memory_order_release);
    }
    Ai8hIdMap dummy_id = {};
    fn<<<segs.cta0[segs.n], 32 * WM * WN, SMEM_BYTES, stream>>>(
        nullptr, xq, xs, nullptr, 0, K, N, xs_stride, 0, dummy_id, segs);
}

// [AI8H-KVF] one segmented launch for n members (see the header). Returns false (nothing launched) when the members do not
// fit it: then the caller's other paths run unchanged.
static bool ai8h_kvf_launch(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n, const ggml_tensor * src1,
                            int K, int N, int act_span) {
    const int mode = ai8h_kvf_mode();
    if (mode == 0 || n > AI8H_SEG_MAX || ctx.curr_stream_no != 0 || !ctx.stream_context().concurrent_events.empty()) {
        return false;
    }
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    Ai8hSegs segs = {};
    segs.n = n;
    int    tiles_total = 0;
    size_t part_floats = 0;
    int    split[AI8H_SEG_MAX];
    for (int k = 0; k < n; ++k) {
        const int M = (int) dsts[k]->src[0]->ne[1];
        if (select_tile_dense(M, K, N, nsm) != TILE_32x16 || N > 16) {
            return false;
        }
        split[k] = ai8h_dense_split_k(M, K, N, 32, 16, 2, nsm);
        segs.M[k]    = M;
        segs.tm[k]   = (M + 31) / 32;
        segs.sk[k]   = split[k];
        segs.w[k]    = dsts[k]->src[0]->data;
        segs.dst[k]  = (float *) dsts[k]->data;
        segs.ctr0[k] = tiles_total;
        segs.cta0[k + 1] = segs.cta0[k] + segs.tm[k] * split[k];
        tiles_total += segs.tm[k];
        if (split[k] > 1) {
            part_floats += (size_t) split[k] * (size_t) N * (size_t) M;
        }
    }

    // the quantized activation: the ACT_SHARE cache (bitwise the same bytes as a fresh rot-quant) or a pool buffer
    const int n_scales_row = K / act_span;
    const int N_pad = (N + 127) & ~127;
    const int xs_stride = (N + 3) & ~3;
    const size_t xs_off = GGML_PAD((size_t) N_pad * K, 256);
    bool shared_hit = false;
    ggml_cuda_ai8h_act_share_allow(src1);
    char * sh = ggml_cuda_ai8h_act_share(ctx, src1, K, N, xs_off + (size_t) n_scales_row * xs_stride * sizeof(float), shared_hit,
                                         act_span);
    ggml_cuda_ai8h_act_share_allow(nullptr);
    ggml_cuda_pool_alloc<int8_t> xq_buf;
    ggml_cuda_pool_alloc<float>  xs_buf;
    int8_t * xq = nullptr;
    float  * xs = nullptr;
    if (sh != nullptr) {
        xq = (int8_t *) sh;
        xs = (float *) (sh + xs_off);
    } else {
        xq = xq_buf.alloc(ctx.pool(), (size_t) N_pad * K);
        xs = xs_buf.alloc(ctx.pool(), (size_t) n_scales_row * xs_stride);
    }

    int * ctr = nullptr;
    if (mode == 2 && part_floats > 0) {
        ctr = ai8h_kvf_counters(ctx, tiles_total);
        if (ctr == nullptr) {
            return false;
        }
    }
    segs.ctr = ctr;

    cudaStream_t stream = ctx.stream();
    if (!shared_hit) {
        launch_rot_quant_act(
            (const float *) src1->data, xq, xs, K, (int) src1->ne[1], (int) src1->ne[2], N, xs_stride,
            src1->nb[1] / (int64_t) sizeof(float), src1->nb[2] / (int64_t) sizeof(float), src1->nb[3] / (int64_t) sizeof(float),
            act_span, stream);
    }

    ggml_cuda_pool_alloc<float> y_part;
    if (part_floats > 0) {
        y_part.alloc(ctx.pool(), part_floats);
    }
    size_t off = 0;
    Ai8hSegRed red = {};
    for (int k = 0; k < n; ++k) {
        if (split[k] > 1) {
            segs.y[k] = y_part.get() + off;
            const size_t nm = (size_t) N * (size_t) segs.M[k];
            off += (size_t) split[k] * nm;
            red.part[red.n] = segs.y[k];
            red.dst[red.n]  = segs.dst[k];
            red.sk[red.n]   = split[k];
            red.tot4[red.n] = (int) (nm >> 2); // M % 16 == 0
            red.f0[red.n + 1] = red.f0[red.n] + red.tot4[red.n];
            red.n++;
        } else {
            segs.y[k] = segs.dst[k];
        }
    }

    const bool lastred = mode == 2 && part_floats > 0;
    if (act_span == 128) {
        if (lastred) ai8h_launch_seg_32x16<128, 2>(xq, xs, K, N, xs_stride, segs, stream);
        else         ai8h_launch_seg_32x16<128, 1>(xq, xs, K, N, xs_stride, segs, stream);
    } else {
        if (lastred) ai8h_launch_seg_32x16<32, 2>(xq, xs, K, N, xs_stride, segs, stream);
        else         ai8h_launch_seg_32x16<32, 1>(xq, xs, K, N, xs_stride, segs, stream);
    }
    if (!lastred && red.n > 0) {
        k_ai8h_splitk_reduce_seg<<<(red.f0[red.n] + 255) / 256, 256, 0, stream>>>(red);
    }
    CUDA_CHECK(cudaGetLastError());
    g_ai8h_coop_fire[0].fetch_add((uint64_t) n, std::memory_order_relaxed);

    const int dev = ctx.device;
    if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES && g_ai8h_kvf_told[dev].exchange(1, std::memory_order_relaxed) == 0) {
        GGML_LOG_INFO("ai8h: KV_FUSE=%d ENGAGED on CUDA device %d: %d AI8H matmuls (K=%d, %d tokens) in one launch, %s "
                      "(GGML_CUDA_AI8H_KV_FUSE=0 disables)\n", mode, dev, n, K, N,
                      lastred ? "split-K summed in the kernel" : (red.n > 0 ? "one split-K reduce launch" : "no split-K"));
    }
    return true;
}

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

bool ggml_cuda_ai8h_kv_fuse_enabled(void) {
    return ai8h_kvf_mode() != 0;
}

bool ggml_cuda_ai8_coop128_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n) {
    if (!(ggml_cuda_m5_ai8h_vgroup_enabled() || ai8h_kvf_mode() != 0) || !ggml_cuda_ai8_coop128_enabled() || n < 2 || n > 8) {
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
    if (ai8h_kvf_launch(ctx, dsts, n, src1, K, N, act_span)) {
        ctx.fusion_stats.m5_ai8h_vgroup++;
        return true;
    }
    if (!ggml_cuda_m5_ai8h_vgroup_enabled()) {
        return false;
    }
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
    for (int k = 0; k < n; ++k) {
        const ggml_tensor * w = dsts[k]->src[0];
        ggml_tensor * dst = dsts[k];
        const int M = (int) w->ne[1];
        // the tail of ggml_cuda_ai8_coop128_mul_mat, unchanged
        const TileKind tile = select_tile_dense(M, K, N, nsm);
        int bm = 0, bn = 0, warps = 0;
        tile_dims(tile, bm, bn, warps);
        // the same slice count as the separate launch (it honors GGML_CUDA_AI8H_SK_WIDE / _SK_MINU too)
        const int split_k = ai8h_dense_split_k(M, K, N, bm, bn, warps, nsm);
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
