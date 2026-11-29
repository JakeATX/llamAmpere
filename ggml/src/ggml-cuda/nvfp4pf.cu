// INKNVFP4K NVFP4PF: NVFP4 MoE prefill launches (kernels in nvfp4pf-kern.cuh), called from the fused scale-MMQ site
#include "nvfp4pf.cuh"
#include "nvfp4-pf-fast.cuh"
#include "nvfp4-pf-bm128w.cuh"
#include "prefill-glue.cuh"

#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>

int ggml_cuda_nvfp4pf_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_NVFP4PF");
        if (!e || !*e) {
            return ggml_cuda_nvfp4_moe_pf_fast_mode() == 128 ? 128 : 64;
        }
        if (!strcmp(e, "k128") || !strcmp(e, "128")) {
            return 128;
        }
        if (!strcmp(e, "k64") || !strcmp(e, "1")) {
            return 64;
        }
        return !strcmp(e, "k32") ? 32 : 0;
    }();
    return mode;
}

// GGML_CUDA_NVFP4PF_MIN_T=<n> overrides the MoE prefill token floor (not gated). Unset = the per-kernel default:
// 64 when the FAST / BM128W kernels run (default ON), 512 for the base / NK kernels.
static int nvfp4pf_min_t_env() {
    static const int v = [] {
        const char * e = getenv("GGML_CUDA_NVFP4PF_MIN_T");
        const int n = (e && *e) ? atoi(e) : 0;
        return n > 0 ? n : 0;
    }();
    return v;
}

int ggml_cuda_nvfp4pf_min_t_for(bool use_fast) {
    const int v = nvfp4pf_min_t_env();
    return v > 0 ? v : (use_fast ? 64 : 512);
}

int ggml_cuda_nvfp4pf_min_t() {
    const int v = nvfp4pf_min_t_env();
    return v > 0 ? v : ggml_cuda_nvfp4pf_min_tok();
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "nk-pf-mm.cuh"
#include "nvfp4-pf-fast.cuh"
#include "nvfp4pf-kern.cuh"

template <int KF, int BN>
static void nvfp4pf_launch_mm(const char * w, int64_t stride_blk, const int8_t * xq, const float * xs, float * y, int M, int K,
        const nvfp4pf_map & map, int max_tiles, const float * s_exp, cudaStream_t stream) {
    constexpr int smem = nvfp4pf_smem_bytes<KF, BN>();
    static_assert(smem + 2*BN*sizeof(int) <= 48*1024, "NVFP4PF: shared memory (+ static srow / scol) above the default limit");
    k_nvfp4pf_mm<KF, BN><<<dim3((M + 63)/64, max_tiles), 256, smem, stream>>>(w, stride_blk, xq, xs, y, M, M, K, map, s_exp, 1.0f);
}

static bool nvfp4pf_split_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_NVFP4PF_SPLIT");
        return e && atoi(e) != 0;
    }();
    return on;
}

bool ggml_cuda_nvfp4pf_try_mode(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst, const ggml_tensor * s_exp, int nk_override) {
    int KF = ggml_cuda_nvfp4pf_mode();
    if (KF == 0 || !ids) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || (cc != GGML_CUDA_CC_AMPERE && cc != 860)) {
        return false;
    }
    const int64_t K = src0->ne[0], M = src0->ne[1], n_expert = src0->ne[2];
    const int64_t ne11 = src1->ne[1], n_used = ids->ne[0], n_tok = ids->ne[1];
    if (!src0->data || !src1->data || !dst->data || !ids->data || K <= 0 || M <= 0 || dst->ne[0] != M || dst->ne[1] != n_used ||
            dst->ne[2] != n_tok || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    // nk_override: -1 = env default (BM128W default-ON -> FAST -> NK -> base), 0 = base, 1 = NK_PF_MM,
    //              2 = shipped BM128W=0 (FAST coop128 for BN=64, NK_PF_MM for BN=128), 3 = explicit BM128W
    const bool use_nk = nk_override == 1 || ((nk_override < 0 || nk_override == 2 || nk_override == 3) && ggml_cuda_nk_pf_mm_enabled());
    // GGML_CUDA_NVFP4PF_SPLIT=1 (default off): K % 64 == 0 (not % 128) on the NK kernel only; FAST / BM128W need K % 128 == 0
    const bool k_split = (K % 128 != 0) && nvfp4pf_split_enabled() && use_nk && K >= 128 && K % 64 == 0;
    const bool k_ok = (K % 128 == 0) || k_split;
    const bool use_fast = !k_split && ((nk_override == 2 || nk_override == 3) ||
                          (nk_override < 0 && ggml_cuda_nvfp4_moe_pf_fast_enabled()));
    if (!use_fast && KF == 128) {
        KF = 64;
    }
    const int min_tok = ggml_cuda_nvfp4pf_min_t_for(use_fast);
    if (src0->type != GGML_TYPE_NVFP4 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
            !k_ok || M % 16 != 0 || K > INT_MAX || M > INT_MAX || n_expert <= 0 || n_expert > NVFP4PF_MAX_EXPERTS ||
            n_tok < min_tok || n_tok > INT_MAX || src0->ne[3] != 1 || src1->ne[2] != n_tok || src1->ne[3] != 1 || ids->ne[2] != 1 ||
            ids->ne[3] != 1) {
        return false;
    }
    if (src0->nb[0] != 36 || src0->nb[1] % 36 != 0 || src0->nb[1] < (size_t) (K/64)*36 || src0->nb[2] % 4 != 0 ||
            (uintptr_t) src0->data % 4 != 0 || (uintptr_t) src1->data % 16 != 0 ||
            src1->nb[1] != (size_t) K*sizeof(float) || src1->nb[2] != (size_t) ne11*src1->nb[1] ||
            dst->nb[1] != (size_t) M*sizeof(float) || dst->nb[2] != (size_t) n_used*dst->nb[1]) {
        return false;
    }
    if (s_exp && (s_exp->type != GGML_TYPE_F32 || !ggml_is_contiguous(s_exp) || ggml_nelements(s_exp) != n_expert)) {
        return false;
    }
    const int64_t n_rows = ne11*n_tok, n_pairs = n_used*n_tok;
    const int64_t stride_blk = src0->nb[1]/36;
    const char * w = (const char *) src0->data;
    const bool try_bm128w = !k_split && ((nk_override == 3) || (nk_override < 0 && use_fast && ggml_cuda_nvfp4_pf_bm128w_enabled())) && KF == 64;
    int bn = try_bm128w
        ? ggml_cuda_nvfp4_pf_bm128w_pick_bn(n_expert, n_pairs)
        : ggml_cuda_nvfp4pf_pick_bn(n_expert, n_pairs, use_fast);
    const bool run_bm128w = try_bm128w && ggml_cuda_nvfp4_pf_bm128w_can_run(KF, bn, w, stride_blk, src0->nb[2], (int) K);
    if (!run_bm128w && try_bm128w) {
        bn = ggml_cuda_nvfp4pf_pick_bn(n_expert, n_pairs, use_fast);
    }
    if (KF == 128 && bn != 128) {
        KF = 64; // BN=64 uses 0-ULP KF=64 coop128 (faster and bit-exact for T=64..512)
    }
    const bool run_fast = !run_bm128w && use_fast && ggml_cuda_nvfp4_pf_fast_can_run(bn, w, stride_blk, src0->nb[2], KF);
    if (!run_fast && KF == 128) {
        KF = 64;
    }
    const int max_tiles = nvfp4pf_max_tiles((int) n_expert, n_pairs, bn);
    if (n_rows > 65535 || n_pairs > INT_MAX || max_tiles > 65535) {  // n_rows is the x quantize grid's y
        return false;
    }

    static std::atomic<int> logged{0};
    static const bool log_all = [] { const char * e = getenv("GGML_CUDA_NVFP4PF_LOG"); return e && atoi(e) != 0; }();
    if (log_all || logged.exchange(1) == 0) {
        GGML_LOG_WARN("NVFP4PF: s8 k%d %s MoE prefill: %s K %lld M %lld experts %lld tokens %lld (bn %d)\n", KF,
            run_bm128w ? "BM128W" : (run_fast ? "FAST" : "base/NK"), dst->name,
            (long long) K, (long long) M, (long long) n_expert, (long long) n_tok, bn);
    }

    cudaStream_t stream = ctx.stream();
    // [PREFILL-GLUE] an opt-in fused GLU / RMS_NORM producer already wrote k_nvfp4pf_xq's bytes for this exact src1
    const int8_t * pre_xq = nullptr;
    const float  * pre_xs = nullptr;
    const bool pre = ggml_cuda_prefill_nvfp4_take(ctx, src1, n_rows, (int) K, KF, pre_xq, pre_xs);
    ggml_cuda_pool_alloc<int8_t> xq(ctx.pool());
    ggml_cuda_pool_alloc<float>  xs(ctx.pool());
    if (!pre) {
        xq.alloc((size_t) n_rows*K);
        xs.alloc((size_t) n_rows*(K/KF));
    }
    const int8_t * xq_use = pre ? pre_xq : xq.get();
    const float  * xs_use = pre ? pre_xs : xs.get();
    ggml_cuda_pool_alloc<int>    work(ctx.pool(), nvfp4pf_work_ints((int) n_expert, n_pairs, max_tiles));
    float * y = (float *) dst->data;
    const float * se = s_exp ? (const float *) s_exp->data : nullptr;

    if (use_fast) {
        ggml_cuda_nvfp4_pf_fast_route((const char *) ids->data, ids->nb[0], ids->nb[1], (int) n_used, (int) n_tok,
            (int) ne11, (int) n_expert, bn, max_tiles, work.get(), y, (int) M, nullptr, nullptr, stream);
    } else {
        k_nvfp4pf_route<<<1, 256, 0, stream>>>((const char *) ids->data, ids->nb[0], ids->nb[1], (int) n_used, (int) n_tok, (int) ne11,
            (int) n_expert, bn, max_tiles, work.get(), y, (int) M);
    }
    CUDA_CHECK(cudaGetLastError());
    const nvfp4pf_map map = nvfp4pf_map_of(work.get(), (int) n_expert, n_pairs, src0->nb[2]);
    const dim3 gq((unsigned) ((K/KF + 3)/4), (unsigned) n_rows);
    if (!pre) {
        if (KF == 128) {
            k_nvfp4pf_xq<128><<<gq, 128, 0, stream>>>((const float *) src1->data, K, xq.get(), xs.get(), (int) K, (int) n_rows);
        } else if (KF == 64) {
            k_nvfp4pf_xq<64><<<gq, 128, 0, stream>>>((const float *) src1->data, K, xq.get(), xs.get(), (int) K, (int) n_rows);
        } else {
            k_nvfp4pf_xq<32><<<gq, 128, 0, stream>>>((const float *) src1->data, K, xq.get(), xs.get(), (int) K, (int) n_rows);
        }
    }
    if (run_bm128w) {
        const nk_pf_map nk_map = { map.hdr, map.exps, map.off, map.rows, map.cols, map.tiles, map.nb02 };
        ggml_cuda_nvfp4_pf_bm128w_launch(bn, w, stride_blk, xq_use, xs_use, y, (int) M, (int) K,
            nk_map, max_tiles, se, ctx.device, stream);
    } else if (run_fast) {
        const nk_pf_map nk_map = { map.hdr, map.exps, map.off, map.rows, map.cols, map.tiles, map.nb02 };
        ggml_cuda_nvfp4_pf_fast_launch(KF, bn, w, stride_blk, xq_use, xs_use, y, (int) M, (int) K,
            nk_map, max_tiles, se, ctx.device, stream);
    } else if (use_nk) {
        const nk_pf_map nk_map = { map.hdr, map.exps, map.off, map.rows, map.cols, map.tiles, map.nb02 };
        ggml_cuda_nk_pf_mm_launch(KF, bn, w, stride_blk, xq_use, xs_use, y, (int) M, (int) K,
            nk_map, max_tiles, se, ctx.device, stream);
    } else if (KF == 64) {
        if (bn == 64) {
            nvfp4pf_launch_mm<64, 64>(w, stride_blk, xq_use, xs_use, y, (int) M, (int) K, map, max_tiles, se, stream);
        } else {
            nvfp4pf_launch_mm<64, 128>(w, stride_blk, xq_use, xs_use, y, (int) M, (int) K, map, max_tiles, se, stream);
        }
    } else {
        if (bn == 64) {
            nvfp4pf_launch_mm<32, 64>(w, stride_blk, xq_use, xs_use, y, (int) M, (int) K, map, max_tiles, se, stream);
        } else {
            nvfp4pf_launch_mm<32, 128>(w, stride_blk, xq_use, xs_use, y, (int) M, (int) K, map, max_tiles, se, stream);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    if (nvfp4pf_min_t_env() > 0 && n_tok < (use_fast ? 64 : 512)) {   // only with GGML_CUDA_NVFP4PF_MIN_T below the default floor: engagement proof
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) {
            fprintf(stderr, "[nvfp4pf-min-t] first launch below the default floor (%d): T=%lld\n", use_fast ? 64 : 512, (long long) n_tok);
        }
    }
    return true;
}

bool ggml_cuda_nvfp4pf_try(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst, const ggml_tensor * s_exp) {
    return ggml_cuda_nvfp4pf_try_mode(ctx, src0, src1, ids, dst, s_exp, -1);
}

double ggml_cuda_nvfp4pf_bench_kern(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst, const ggml_tensor * s_exp, int use_nk, int warmup, int iters) {
    int KF = ggml_cuda_nvfp4pf_mode();
    if (KF == 0 || !src0 || !src1 || !ids || !dst || !src0->data || !src1->data || !ids->data || !dst->data || iters <= 0) {
        return -1.0;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || (cc != GGML_CUDA_CC_AMPERE && cc != 860)) {
        return -1.0;
    }
    const int64_t K = src0->ne[0], M = src0->ne[1], n_expert = src0->ne[2];
    const int64_t ne11 = src1->ne[1], n_used = ids->ne[0], n_tok = ids->ne[1];
    const bool use_fast = (use_nk == 2 || use_nk == 3);
    if (!use_fast && KF == 128) {
        KF = 64;
    }
    const bool k_ok = (K % 128 == 0) || (!use_fast && nvfp4pf_split_enabled() && use_nk == 1 && K >= 128 && K % 64 == 0);
    const int min_tok = ggml_cuda_nvfp4pf_min_t_for(use_fast);
    if (K <= 0 || M <= 0 || !k_ok || M % 16 != 0 || n_expert <= 0 || n_expert > NVFP4PF_MAX_EXPERTS || n_tok < min_tok) {
        return -1.0;
    }
    const int64_t n_rows = ne11 * n_tok, n_pairs = n_used * n_tok;
    const int64_t stride_blk = src0->nb[1] / 36;
    const char * w = (const char *) src0->data;
    const bool try_bm128w = (use_nk == 3) && KF == 64;
    int bn = try_bm128w
        ? ggml_cuda_nvfp4_pf_bm128w_pick_bn(n_expert, n_pairs)
        : ggml_cuda_nvfp4pf_pick_bn(n_expert, n_pairs, use_fast);
    const bool run_bm128w = try_bm128w && ggml_cuda_nvfp4_pf_bm128w_can_run(KF, bn, w, stride_blk, src0->nb[2], (int) K);
    if (!run_bm128w && try_bm128w) {
        bn = ggml_cuda_nvfp4pf_pick_bn(n_expert, n_pairs, use_fast);
    }
    if (KF == 128 && bn != 128) {
        KF = 64;
    }
    const bool run_fast = !run_bm128w && use_fast && ggml_cuda_nvfp4_pf_fast_can_run(bn, w, stride_blk, src0->nb[2], KF);
    if (!run_fast && KF == 128) {
        KF = 64;
    }
    const int max_tiles = nvfp4pf_max_tiles((int) n_expert, n_pairs, bn);
    if (n_rows > 65535 || n_pairs > INT_MAX || max_tiles > 65535) {
        return -1.0;
    }

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool_alloc<int8_t> xq(ctx.pool(), (size_t) n_rows * K);
    ggml_cuda_pool_alloc<float>  xs(ctx.pool(), (size_t) n_rows * (K / KF));
    ggml_cuda_pool_alloc<int>    work(ctx.pool(), nvfp4pf_work_ints((int) n_expert, n_pairs, max_tiles));
    float * y = (float *) dst->data;
    const float * se = s_exp ? (const float *) s_exp->data : nullptr;

    if (use_fast) {
        ggml_cuda_nvfp4_pf_fast_route((const char *) ids->data, ids->nb[0], ids->nb[1], (int) n_used, (int) n_tok, (int) ne11,
            (int) n_expert, bn, max_tiles, work.get(), y, (int) M, nullptr, nullptr, stream);
    } else {
        k_nvfp4pf_route<<<1, 256, 0, stream>>>((const char *) ids->data, ids->nb[0], ids->nb[1], (int) n_used, (int) n_tok, (int) ne11,
            (int) n_expert, bn, max_tiles, work.get(), y, (int) M);
    }
    CUDA_CHECK(cudaGetLastError());
    const nvfp4pf_map map = nvfp4pf_map_of(work.get(), (int) n_expert, n_pairs, src0->nb[2]);
    const nk_pf_map nk_map = { map.hdr, map.exps, map.off, map.rows, map.cols, map.tiles, map.nb02 };
    const dim3 gq((unsigned) ((K / KF + 3) / 4), (unsigned) n_rows);
    if (KF == 128) {
        k_nvfp4pf_xq<128><<<gq, 128, 0, stream>>>((const float *) src1->data, K, xq.get(), xs.get(), (int) K, (int) n_rows);
    } else if (KF == 64) {
        k_nvfp4pf_xq<64><<<gq, 128, 0, stream>>>((const float *) src1->data, K, xq.get(), xs.get(), (int) K, (int) n_rows);
    } else {
        k_nvfp4pf_xq<32><<<gq, 128, 0, stream>>>((const float *) src1->data, K, xq.get(), xs.get(), (int) K, (int) n_rows);
    }
    CUDA_CHECK(cudaGetLastError());

    auto launch_mm = [&]() {
        if (run_bm128w) {
            ggml_cuda_nvfp4_pf_bm128w_launch(bn, w, stride_blk, xq.get(), xs.get(), y, (int) M, (int) K,
                nk_map, max_tiles, se, ctx.device, stream);
        } else if (run_fast) {
            ggml_cuda_nvfp4_pf_fast_launch(KF, bn, w, stride_blk, xq.get(), xs.get(), y, (int) M, (int) K,
                nk_map, max_tiles, se, ctx.device, stream);
        } else if (use_nk > 0) {
            ggml_cuda_nk_pf_mm_launch(KF, bn, w, stride_blk, xq.get(), xs.get(), y, (int) M, (int) K,
                nk_map, max_tiles, se, ctx.device, stream);
        } else if (KF == 64) {
            if (bn == 64) {
                nvfp4pf_launch_mm<64, 64>(w, stride_blk, xq.get(), xs.get(), y, (int) M, (int) K, map, max_tiles, se, stream);
            } else {
                nvfp4pf_launch_mm<64, 128>(w, stride_blk, xq.get(), xs.get(), y, (int) M, (int) K, map, max_tiles, se, stream);
            }
        } else {
            if (bn == 64) {
                nvfp4pf_launch_mm<32, 64>(w, stride_blk, xq.get(), xs.get(), y, (int) M, (int) K, map, max_tiles, se, stream);
            } else {
                nvfp4pf_launch_mm<32, 128>(w, stride_blk, xq.get(), xs.get(), y, (int) M, (int) K, map, max_tiles, se, stream);
            }
        }
    };

    for (int i = 0; i < warmup; ++i) {
        launch_mm();
    }
    CUDA_CHECK(cudaGetLastError());
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int i = 0; i < iters; ++i) {
        launch_mm();
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return (double) ms * 1000.0 / (double) iters;
}
#else
bool ggml_cuda_nvfp4pf_try_mode(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *,
        const ggml_tensor *, int) {
    return false;
}
bool ggml_cuda_nvfp4pf_try(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *,
        const ggml_tensor *) {
    return false;
}
double ggml_cuda_nvfp4pf_bench_kern(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *,
        ggml_tensor *, const ggml_tensor *, int, int, int) {
    return -1.0;
}
#endif
