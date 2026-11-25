// [GFFN-P9-XQ] Emit KF=64 NVFP4PF int8 activation in the NK_PF_MM gate_up SITU epilogue
// (opt-in GGML_CUDA_GFFN_P9_XQ=1, default OFF; needs GGML_CUDA_GFFN_P9=1 and NK_PF_MM on).
// Writes both the normal f32 SITU output (bit-identical) and bit-identical xq/xs to
// k_nvfp4pf_xq<64> into ctx.prefill_act_cache so the down GEMM takes it and skips k_nvfp4pf_xq.

#include "gffn-p9-xq.cuh"
#include "prefill-glue.cuh"

#include <atomic>
#include <cstdint>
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

static bool gffn_p9_xq_aliases_input(
        const ggml_backend_cuda_context::prefill_act_entry & c,
        const int8_t * xq_in, const float * xs_in) {
    if (!c.ptr || c.cap == 0) {
        return false;
    }
    const uintptr_t base = (uintptr_t) c.ptr;
    const uintptr_t end  = base + c.cap;
    const uintptr_t q    = (uintptr_t) xq_in;
    const uintptr_t s    = (uintptr_t) xs_in;
    return (q >= base && q < end) || (s >= base && s < end);
}

static size_t gffn_p9_xq_cache_bytes(const ggml_backend_cuda_context & ctx) {
    size_t total = 0;
    for (const auto & c : ctx.prefill_act_cache.entries) {
        if (c.ptr && c.dev == ctx.device) {
            total += c.cap;
        }
        for (const auto & r : c.retired) {
            if (r.ptr && r.dev == ctx.device) {
                total += r.cap;
            }
        }
    }
    return total;
}

static bool gffn_p9_xq_alloc_buf(
        ggml_backend_cuda_context & ctx,
        ggml_backend_cuda_context::prefill_act_entry * e,
        const size_t alloc_bytes) {
    if (e->ptr && e->dev == ctx.device && e->cap >= alloc_bytes) {
        return true;
    }
    ggml_cuda_set_device(ctx.device);
    char * new_ptr = nullptr;
    if (cudaMalloc(&new_ptr, alloc_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (e->ptr) {
        // Keep previously allocated buffer alive until context teardown for safe graph replay.
        e->retired.push_back({ e->ptr, e->cap, e->dev });
    }
    e->ptr = new_ptr;
    e->cap = alloc_bytes;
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

    const size_t xq_bytes   = GGML_PAD((size_t) n_pairs * (size_t) F, (size_t) 256);
    const size_t xs_bytes   = (size_t) n_pairs * (size_t) (F / 64) * sizeof(float);
    const size_t need_bytes = xq_bytes + xs_bytes;

    // Reserve a prefill_act_cache entry that never aliases xq_in / xs_in (keeps pf_find's invariant
    // even if take cleared the norm entry to NONE just before this call) and never evicts a live entry.
    auto & pc = ctx.prefill_act_cache;
    constexpr int n_slots = (int) (sizeof(pc.entries) / sizeof(pc.entries[0]));
    auto is_reusable = [&](const ggml_backend_cuda_context::prefill_act_entry & c) {
        if (gffn_p9_xq_aliases_input(c, xq_in, xs_in)) {
            return false;
        }
        return c.kind == ggml_backend_cuda_context::PREFILL_ACT_NONE ||
               c.epoch != ctx.graph_epoch ||
               (c.src1 == act && c.dev == ctx.device);
    };

    // Pass 1: zero-alloc best-fit reuse (prefer smallest sufficient buffer; tie-break toward high index).
    ggml_backend_cuda_context::prefill_act_entry * e = nullptr;
    for (int idx = n_slots - 1; idx >= 0; --idx) {
        auto & c = pc.entries[idx];
        if (!is_reusable(c) || !c.ptr || c.dev != ctx.device || c.cap < need_bytes) {
            continue;
        }
        if (!e || c.cap < e->cap || (c.cap == e->cap && c.src1 == act && e->src1 != act)) {
            e = &c;
        }
    }

    // Pass 2: capped allocation (hard 64 MiB limit on total non-pool prefill_act_cache bytes on this device;
    // two-tier sizing avoids intermediate retired buffers across ub 512..4096 ladders).
    if (!e) {
        constexpr size_t MAX_NONPOOL = 64ull << 20;
        constexpr size_t TIER_1024   = GGML_PAD((size_t) 8 * 1024 * 1152, (size_t) 256) +
                                       (size_t) 8 * 1024 * (1152 / 64) * sizeof(float);
        constexpr size_t TIER_4096   = GGML_PAD((size_t) 8 * 4096 * 1152, (size_t) 256) +
                                       (size_t) 8 * 4096 * (1152 / 64) * sizeof(float);
        const size_t cache_bytes = gffn_p9_xq_cache_bytes(ctx);
        size_t alloc_bytes = need_bytes;
        if (need_bytes <= TIER_1024 && cache_bytes + TIER_1024 <= MAX_NONPOOL) {
            alloc_bytes = TIER_1024;
        } else if (need_bytes <= TIER_4096 && cache_bytes + TIER_4096 <= MAX_NONPOOL) {
            alloc_bytes = TIER_4096;
        }
        if (cache_bytes + alloc_bytes > MAX_NONPOOL) {
            return false;
        }
        // Prefer matching act slot, else highest-index empty slot (keeps E3 away from pf_reserve's low-index slots),
        // else smallest reusable buffer to minimize retired VRAM.
        for (int idx = n_slots - 1; idx >= 0; --idx) {
            auto & c = pc.entries[idx];
            if (is_reusable(c) && c.src1 == act && c.dev == ctx.device) {
                e = &c;
                break;
            }
        }
        if (!e) {
            for (int idx = n_slots - 1; idx >= 0; --idx) {
                auto & c = pc.entries[idx];
                if (is_reusable(c) && !c.ptr) {
                    e = &c;
                    break;
                }
            }
        }
        if (!e) {
            for (int idx = n_slots - 1; idx >= 0; --idx) {
                auto & c = pc.entries[idx];
                if (is_reusable(c) && (!e || c.cap < e->cap)) {
                    e = &c;
                }
            }
        }
        if (!e || !gffn_p9_xq_alloc_buf(ctx, e, alloc_bytes)) {
            return false;
        }
    }

    int8_t * y_xq = (int8_t *) e->ptr;
    float  * y_xs = (float *) (e->ptr + xq_bytes);

    ggml_cuda_nk_pf_mm_launch_situ_xq(bn, w, stride_blk, xq_in, xs_in, (float *) act->data, y_xq, y_xs,
        M, K, nk_map, max_tiles, s_exp, situ, ctx.device, stream);
    k_gffn_p9_xq_zero_invalid<<<1, 256, 0, stream>>>((const char *) ids->data, ids->nb[0], ids->nb[1],
        n_used, n_tok, n_expert, F, nk_map, y_xq, y_xs);
    CUDA_CHECK(cudaGetLastError());

    // Drop any stale non-aliasing entry for the same act tensor before publishing the chosen slot.
    for (auto & c : pc.entries) {
        if (&c != e && c.src1 == act && c.dev == ctx.device && !gffn_p9_xq_aliases_input(c, xq_in, xs_in)) {
            c.src1     = nullptr;
            c.data     = nullptr;
            c.kind     = ggml_backend_cuda_context::PREFILL_ACT_NONE;
            c.rem_uses = 0;
        }
    }

    e->src1     = act;
    e->data     = act->data;
    e->epoch    = ctx.graph_epoch;
    e->n_rows   = n_pairs;
    e->k        = F;
    e->k_padded = F;
    e->kind     = ggml_backend_cuda_context::PREFILL_ACT_NVFP4PF;
    e->param    = 64;
    e->aux_off  = xq_bytes;
    e->rem_uses = 1;
    e->born     = ++pc.tick;
    e->last_use = e->born;

    static std::atomic<const void *> last_logged_ctx{nullptr};
    if (last_logged_ctx.exchange(&ctx) != &ctx) {
        const double cache_mib = (double) gffn_p9_xq_cache_bytes(ctx) / (1024.0 * 1024.0);
        GGML_LOG_WARN("GFFN-P9-XQ: engaged (emitting KF=64 int8 activation in SITU epilogue): %s F %d rows %lld (bn %d, cache %.2f MiB)\n",
            act->name, F, (long long) n_pairs, bn, cache_mib);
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
