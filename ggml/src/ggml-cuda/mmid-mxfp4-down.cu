// =================================================================================================
// LLAMA_NANO_MMID_DOWN: sm_86 large-K MXFP4 routed-expert MUL_MAT_ID dispatch
//   Target: GGML_TYPE_MXFP4, K >= 2048, K % 512 == 0, ne11 == n_ids, n_tok = 1..8, n_routes <= 128
//           (primary target: ffn_moe_down M=768, K=4096, n_exp=512, n_ids=10).
//   Default ON on sm_86 (LLAMA_NANO_MMID_DOWN=0 or LLAMA_DEFAULTS=legacy disables;
//   LLAMA_NANO_MMID_DOWN_MAX_TOK=1..8 caps n_tok;
//   LLAMA_NANO_MMID_DOWN_BCAST_X=1 optionally allows ne11 == 1 large-K shapes).
// =================================================================================================

#include "mmid-mxfp4-down.cuh"
#include "mmid-mxfp4-down-kernels.cuh"
#include "moe-fused-relu2-q8.cuh"
#include "ggml-backend-impl.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

static std::atomic<uint32_t> g_mmid_mxfp4_down_logged_mask{0};
static std::atomic<uint64_t> g_mmid_mxfp4_down_fires[5] = {};
static std::atomic<uint64_t> g_mmid_mxfp4_down_path_logs{0};

static bool mmid_mxfp4_down_env_enabled() {
    static const bool on = mmid_mxfp4_down_env_enabled_str(
        std::getenv("LLAMA_NANO_MMID_DOWN"), std::getenv("LLAMA_DEFAULTS"));
    return on;
}

static int mmid_mxfp4_down_env_max_tok() {
    static const int max_tok = mmid_mxfp4_down_parse_max_tok_env(
        std::getenv("LLAMA_NANO_MMID_DOWN_MAX_TOK"), MMID_MXFP4_DOWN_MAX_TOK);
    return max_tok;
}

static bool mmid_mxfp4_down_env_bcast_x() {
    static const bool on = mmid_mxfp4_down_parse_bool_env(std::getenv("LLAMA_NANO_MMID_DOWN_BCAST_X"), false);
    return on;
}

static int mmid_mxfp4_down_path_log_level() {
    static const int lvl = [] {
        const char * val = std::getenv("GGML_CUDA_PATH_LOG");
        return (val && val[0] != '\0') ? std::atoi(val) : 0;
    }();
    return lvl;
}

static bool mmid_mxfp4_down_device_supported(int cc) {
#if defined(__CUDA_ARCH_LIST__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (cc != GGML_CUDA_CC_AMPERE_GA10X || ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    static const bool force_jit = mmid_mxfp4_down_parse_bool_env(std::getenv("CUDA_FORCE_PTX_JIT"), false) ||
                                  mmid_mxfp4_down_parse_bool_env(std::getenv("CUDA_FORCE_JIT"), false);
    return !force_jit || ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_AMPERE - 1) < 0;
#else
    (void) cc;
    return false;
#endif
}

static void mmid_mxfp4_down_log_once(int device, const ggml_tensor * src0, int n_ids, int n_tok) {
    if (device < 0 || device >= 32) {
        return;
    }
    const uint32_t bit = 1u << (unsigned) device;
    if ((g_mmid_mxfp4_down_logged_mask.fetch_or(bit, std::memory_order_relaxed) & bit) == 0u) {
        fprintf(stderr,
                "[MMID-MXFP4-DOWN] ENGAGED device %d: first routed MUL_MAT_ID type=%s M=%lld K=%lld n_exp=%lld n_ids=%d n_tok=%d\n",
                device, ggml_type_name(src0->type),
                (long long) src0->ne[1], (long long) src0->ne[0], (long long) src0->ne[2],
                n_ids, n_tok);
    }
    if (mmid_mxfp4_down_path_log_level() > 0) {
        const uint64_t n = g_mmid_mxfp4_down_path_logs.fetch_add(1, std::memory_order_relaxed);
        if (n < 64u) {
            fprintf(stderr,
                    "PATHFAM fam=mmid-mxfp4-down op=mul_mat_id type=%s nx=%d tensor=%s ne=%lld,%lld,%lld\n",
                    ggml_type_name(src0->type), n_tok, src0->name,
                    (long long) src0->ne[0], (long long) src0->ne[1], (long long) src0->ne[2]);
        }
    }
}

static bool mmid_mxfp4_down_claims(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, mmid_mxfp4_down_desc & d) {
    if (!mmid_mxfp4_down_env_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!mmid_mxfp4_down_device_supported(cc)) {
        return false;
    }
    const ggml_tensor * src0 = (dst != nullptr) ? dst->src[0] : nullptr;
    const bool w_is_host = (src0 != nullptr && src0->buffer != nullptr && ggml_backend_buffer_is_host(src0->buffer));
    d = mmid_mxfp4_down_desc_from_tensor(dst, w_is_host);
    const mmid_mxfp4_down_policy pol = {
        true,
        mmid_mxfp4_down_env_max_tok(),
        mmid_mxfp4_down_env_bcast_x(),
    };
    return mmid_mxfp4_down_supported(d, pol, /*require_nonnull_data=*/true);
}

} // namespace

bool ggml_cuda_mmid_mxfp4_down_would_claim(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    (void) ctx;
    (void) dst;
    return false;
#else
    mmid_mxfp4_down_desc d;
    return mmid_mxfp4_down_claims(ctx, dst, d);
#endif
}

bool ggml_cuda_mmid_mxfp4_down_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    (void) ctx;
    (void) dst;
    return false;
#else
    mmid_mxfp4_down_desc d;
    if (!mmid_mxfp4_down_claims(ctx, dst, d)) {
        return false;
    }
    const ggml_tensor * src0 = dst->src[0];

    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    const int K        = (int) d.K;
    const int M        = (int) d.M;
    const int n_exp    = (int) d.n_exp;
    const int n_ids    = (int) d.n_ids;
    const int n_tok    = (int) d.n_tok;
    const int ne11     = (int) d.ne11;
    const int nb       = K / MMID_MXFP4_DOWN_QK;
    const int n_routes = n_ids * n_tok;
    const int n_xvecs  = (ne11 == 1) ? n_tok : n_routes;

    const int64_t w_nb2  = (int64_t) d.w_nb2;
    const int64_t x_s1   = (int64_t) (d.x_nb1 / sizeof(float));
    const int64_t x_s2   = (int64_t) (d.x_nb2 / sizeof(float));
    const int64_t y_s1   = (int64_t) (d.y_nb1 / sizeof(float));
    const int64_t y_s2   = (int64_t) (d.y_nb2 / sizeof(float));
    const int ids_stride = (int) (d.i_nb1 / sizeof(int32_t));
    cudaStream_t stream  = ctx.stream();

    // Allocate SoA swizzled Q8_1 scratch from the capture-safe context pool.
    // A fused relu^2 producer may already have written this layout; then Launch 1 is skipped.
    const size_t d_off         = mmid_mxfp4_down_q8_d_offset(n_xvecs, nb);
    const size_t scratch_bytes = mmid_mxfp4_down_scratch_bytes(n_xvecs, nb);
    char * prequant = ggml_cuda_moe_fused_act_lookup(ctx, dst, MOE_FUSED_LAYOUT_SOA, scratch_bytes);
    ggml_cuda_pool_alloc<char> scratch(ctx.pool());
    char * scratch_ptr = prequant != nullptr ? prequant : scratch.alloc(scratch_bytes);
    int8_t * q8_qs = reinterpret_cast<int8_t *>(scratch_ptr);
    half   * q8_d  = reinterpret_cast<half *>(scratch_ptr + d_off);

    // Launch 1: active-only 1-shot swizzled Q8_1 quantization
    if (prequant == nullptr) {
        const dim3 q_grid((unsigned) ((nb + 7) / 8), (unsigned) n_xvecs);
        mmid_mxfp4_down::k_quant_q8_1<<<q_grid, 256, 0, stream>>>(
            (const float *) src1->data, (const int32_t *) ids->data,
            q8_qs, q8_d, nb, n_exp, n_ids, ne11, x_s1, x_s2, ids_stride);
        CUDA_CHECK(cudaGetLastError());
    }

    // Launch 2: 0-ULP cooperative-K at n_tok==1; 0-SMEM deduplicated 1-row/warp GEMV at n_tok=2..8.
    int fire_bucket = 4;
    if (n_tok == 1) {
        fire_bucket = 0;
        const dim3 g1_grid((unsigned) M, (unsigned) n_ids);
        mmid_mxfp4_down::k_gemv_t1<<<g1_grid, 128, 0, stream>>>(
            (const uint8_t *) src0->data, q8_qs, q8_d, (const int32_t *) ids->data, (float *) dst->data,
            M, nb, n_exp, n_ids, ne11, w_nb2, y_s1);
    } else {
        const dim3 g_grid((unsigned) ((M + 3) / 4), (unsigned) n_routes);
        if (n_tok == 2) {
            fire_bucket = 1;
            mmid_mxfp4_down::k_gemv<2><<<g_grid, 128, 0, stream>>>(
                (const uint8_t *) src0->data, q8_qs, q8_d, (const int32_t *) ids->data, (float *) dst->data,
                M, nb, n_exp, n_ids, n_tok, ne11, w_nb2, y_s1, y_s2, ids_stride);
        } else if (n_tok == 3) {
            fire_bucket = 2;
            mmid_mxfp4_down::k_gemv<3><<<g_grid, 128, 0, stream>>>(
                (const uint8_t *) src0->data, q8_qs, q8_d, (const int32_t *) ids->data, (float *) dst->data,
                M, nb, n_exp, n_ids, n_tok, ne11, w_nb2, y_s1, y_s2, ids_stride);
        } else if (n_tok == 4) {
            fire_bucket = 3;
            mmid_mxfp4_down::k_gemv<4><<<g_grid, 128, 0, stream>>>(
                (const uint8_t *) src0->data, q8_qs, q8_d, (const int32_t *) ids->data, (float *) dst->data,
                M, nb, n_exp, n_ids, n_tok, ne11, w_nb2, y_s1, y_s2, ids_stride);
        } else {
            fire_bucket = 4;
            mmid_mxfp4_down::k_gemv<6><<<g_grid, 128, 0, stream>>>(
                (const uint8_t *) src0->data, q8_qs, q8_d, (const int32_t *) ids->data, (float *) dst->data,
                M, nb, n_exp, n_ids, n_tok, ne11, w_nb2, y_s1, y_s2, ids_stride);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    g_mmid_mxfp4_down_fires[fire_bucket].fetch_add(1, std::memory_order_relaxed);
    mmid_mxfp4_down_log_once(ctx.device, src0, n_ids, n_tok);
    return true;
#endif
}

extern "C" {

uint64_t ggml_cuda_mmid_mxfp4_down_fire_count(int which) {
    if (which == -1) {
        uint64_t sum = 0;
        for (int i = 0; i < 5; ++i) {
            sum += g_mmid_mxfp4_down_fires[i].load(std::memory_order_relaxed);
        }
        return sum;
    }
    if (which < 0 || which >= 5) {
        return 0;
    }
    return g_mmid_mxfp4_down_fires[which].load(std::memory_order_relaxed);
}

void ggml_cuda_mmid_mxfp4_down_reset_fire_count(void) {
    for (int i = 0; i < 5; ++i) {
        g_mmid_mxfp4_down_fires[i].store(0, std::memory_order_relaxed);
    }
    g_mmid_mxfp4_down_path_logs.store(0, std::memory_order_relaxed);
}

} // extern "C"
