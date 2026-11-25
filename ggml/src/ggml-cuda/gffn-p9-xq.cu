// [GFFN-P9-XQ] Emit KF=64 NVFP4PF int8 activation in the NK_PF_MM gate_up SITU epilogue
// (opt-in GGML_CUDA_GFFN_P9_XQ=1, default OFF; needs GGML_CUDA_GFFN_P9=1 and NK_PF_MM on).
// Writes both the normal f32 SITU output (bit-identical) and bit-identical xq/xs to
// k_nvfp4pf_xq<64> into ctx.prefill_act_cache so the down GEMM takes it and skips k_nvfp4pf_xq.

#include "gffn-p9-xq.cuh"
#include "prefill-glue.cuh"

#include <atomic>
#include <cstdlib>

static std::atomic<int64_t> g_gffn_p9_xq_count{0};

bool ggml_cuda_gffn_p9_xq_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_GFFN_P9_XQ");
        return e && *e && atoi(e) != 0;
    }();
    return on;
}

int64_t ggml_cuda_gffn_p9_xq_count() {
    return g_gffn_p9_xq_count.load();
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Zero xq/xs rows of any invalid expert id (< 0 or >= n_expert) so the cache matches k_nvfp4pf_xq
// on k_nvfp4pf_route's zeroed columns. Fast-exits in 1 read when all ids are valid.
static __global__ void __launch_bounds__(256) k_gffn_p9_xq_zero_invalid(
        const char * __restrict__ ids, const int64_t ids_nb0, const int64_t ids_nb1,
        const int n_used, const int n_tok, const int n_expert, const int F,
        const nk_pf_map map, int8_t * __restrict__ y_xq, float * __restrict__ y_xs) {
    const int n_pairs = n_used * n_tok;
    if (map.off[map.hdr[0]] == n_pairs) {
        return;
    }
    const int nb = F / 64;
    for (int p = threadIdx.x; p < n_pairs; p += 256) {
        const int e = *(const int32_t *) (ids + (p % n_used) * ids_nb0 + (p / n_used) * ids_nb1);
        if (e < 0 || e >= n_expert) {
            int8_t * qrow = y_xq + (int64_t) p * F;
            for (int i = 0; i < F; ++i) {
                qrow[i] = 0;
            }
            float * srow = y_xs + (int64_t) p * nb;
            for (int kb = 0; kb < nb; ++kb) {
                srow[kb] = 0.0f;
            }
        }
    }
}

static bool gffn_p9_xq_alloc_buf(
        ggml_backend_cuda_context & ctx,
        ggml_backend_cuda_context::prefill_act_entry * e,
        const size_t bytes) {
    if (e->ptr && e->dev == ctx.device && e->cap >= bytes) {
        return true;
    }
    if (e->ptr) {
        // Keep previously allocated buffer alive until context teardown for safe graph replay.
        e->retired.push_back({ e->ptr, e->cap, e->dev });
        e->ptr = nullptr;
        e->cap = 0;
        e->dev = -1;
    }
    ggml_cuda_set_device(ctx.device);
    char * new_ptr = nullptr;
    if (cudaMalloc(&new_ptr, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    e->ptr = new_ptr;
    e->cap = bytes;
    e->dev = ctx.device;
    return true;
}

bool ggml_cuda_gffn_p9_xq_try_launch(
        ggml_backend_cuda_context & ctx,
        const char * w, const int64_t stride_blk,
        const int8_t * xq_in, const float * xs_in,
        ggml_tensor * act, const ggml_tensor * ids,
        const int M, const int K, const int n_expert, const int n_used, const int n_tok, const int bn,
        const nk_pf_map & nk_map, const int max_tiles,
        const float * s_exp, const ink_situ_params & situ, const int KF) {
    if (!ggml_cuda_gffn_p9_xq_on() || !ggml_cuda_prefill_any_on() || KF != 64) {
        return false;
    }
    const int F = M / 2;
    const int64_t n_pairs = (int64_t) n_used * (int64_t) n_tok;
    // Guard parity with nvfp4pf down GEMM (K_down % 128 == 0, n_rows <= 65535, 16-byte aligned act)
    // and prefill-glue producer cache (main stream, no borrowed scratch, no concurrent events, no capture).
    if (F <= 0 || F % 64 != 0 || F % 128 != 0 || n_pairs <= 0 || n_pairs > 65535) {
        return false;
    }
    if (!act || !act->data || act->type != GGML_TYPE_F32 || !ggml_is_contiguous(act) ||
        ((uintptr_t) act->data & 15u) != 0u) {
        return false;
    }
    if (ctx.curr_stream_no != 0 || ctx.scratch_borrowed ||
        !ctx.stream_context().concurrent_events.empty()) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        return false;
    }

    // Reserve a free prefill_act_cache entry without evicting another live entry in this graph epoch.
    auto & pc = ctx.prefill_act_cache;
    ggml_backend_cuda_context::prefill_act_entry * e = nullptr;
    for (auto & c : pc.entries) {
        if (c.src1 == act && c.dev == ctx.device) {
            e = &c;
            break;
        }
    }
    if (!e) {
        for (auto & c : pc.entries) {
            if (c.kind == ggml_backend_cuda_context::PREFILL_ACT_NONE || c.epoch != ctx.graph_epoch) {
                e = &c;
                break;
            }
        }
    }
    if (!e) {
        return false;
    }

    const size_t xq_bytes = GGML_PAD((size_t) n_pairs * (size_t) F, 256);
    const size_t xs_bytes = (size_t) n_pairs * (size_t) (F / 64) * sizeof(float);
    e->src1     = nullptr;
    e->data     = nullptr;
    e->kind     = ggml_backend_cuda_context::PREFILL_ACT_NONE;
    e->rem_uses = 0;
    if (!gffn_p9_xq_alloc_buf(ctx, e, xq_bytes + xs_bytes)) {
        return false;
    }

    int8_t * y_xq = (int8_t *) e->ptr;
    float  * y_xs = (float *) (e->ptr + xq_bytes);

    ggml_cuda_nk_pf_mm_launch_situ_xq(bn, w, stride_blk, xq_in, xs_in, (float *) act->data, y_xq, y_xs,
        M, K, nk_map, max_tiles, s_exp, situ, ctx.device, stream);
    k_gffn_p9_xq_zero_invalid<<<1, 256, 0, stream>>>((const char *) ids->data, ids->nb[0], ids->nb[1],
        n_used, n_tok, n_expert, F, nk_map, y_xq, y_xs);
    CUDA_CHECK(cudaGetLastError());

    e->src1     = act;
    e->data     = act->data;
    e->epoch    = ctx.graph_epoch;
    e->n_rows   = n_pairs;
    e->k        = F;
    e->k_padded = F;
    e->kind     = ggml_backend_cuda_context::PREFILL_ACT_NVFP4PF;
    e->param    = 64;
    e->aux_off  = xq_bytes;
    e->rem_uses = 0;
    e->born     = ++pc.tick;
    e->last_use = e->born;

    static std::atomic<int> logged{0};
    if (logged.exchange(1) == 0) {
        GGML_LOG_INFO("GFFN-P9-XQ: emitting KF=64 int8 activation in SITU epilogue: %s F %d rows %lld (bn %d)\n",
            act->name, F, (long long) n_pairs, bn);
    }
    g_gffn_p9_xq_count.fetch_add(1);
    return true;
}

#else

bool ggml_cuda_gffn_p9_xq_try_launch(
        ggml_backend_cuda_context &, const char *, int64_t, const int8_t *, const float *,
        ggml_tensor *, const ggml_tensor *, int, int, int, int, int, int,
        const nk_pf_map &, int, const float *, const ink_situ_params &, int) {
    return false;
}

#endif
