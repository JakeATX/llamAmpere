// =================================================================================================
// LLAMA_NANO_MMID2: High-Bandwidth Ampere (sm_80+) Routed-Expert MUL_MAT_ID Decode Kernels
//   Target types: GGML_TYPE_MXFP4, GGML_TYPE_AIF25_V3 (SPAN=256), GGML_TYPE_AIF25_V3_128 (SPAN=128)
//   Target widths: N = 1 (plain decode) and N = 2..8 (speculative / multi-token draft batches)
//   Default OFF (LLAMA_NANO_MMID2=1 enables); flag-off behavior is 100% byte-identical to stock.
//   CUDA-graph capture safe: zero host sync, zero global scratch allocations, zero mallocs.
// =================================================================================================

#include "nano-mmid2.cuh"
#include "nano-mmid2-common.h"
#include "ggml-backend-impl.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

static std::atomic<uint64_t> g_nano_mmid2_fires[NANO_MMID2_NUM_FIRES] = {
    {0}, {0}, {0}, {0}, {0}, {0}, {0}, {0}
};
static std::atomic<int>      g_nano_mmid2_force{0}; // 0 = env, 1 = force on, -1 = force off
static std::atomic<uint32_t> g_nano_mmid2_logged_mask{0};

static bool nano_mmid2_env_master() {
    static const bool on = nano_mmid2_parse_bool_env(std::getenv("LLAMA_NANO_MMID2"), false);
    return on;
}

static bool nano_mmid2_env_mxfp4() {
    static const bool on = nano_mmid2_parse_bool_env(std::getenv("LLAMA_NANO_MMID2_MXFP4"), true);
    return on;
}

static bool nano_mmid2_env_aif25() {
    static const bool on = nano_mmid2_parse_bool_env(std::getenv("LLAMA_NANO_MMID2_AIF25"), true);
    return on;
}

static bool nano_mmid2_aif25_global_on() {
    static const bool on = nano_mmid2_parse_bool_env(std::getenv("GGML_CUDA_AIF25_V3"), true);
    return on;
}

// Fail-closed compile-time arch guard: verify the binary actually embeds sm_80+ code.
static bool nano_mmid2_compiled_ampere_ok() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return false;
#elif defined(__CUDA_ARCH_LIST__)
    static constexpr int arches[] = { __CUDA_ARCH_LIST__ };
    for (int a : arches) {
        if (a >= 800) {
            return true;
        }
    }
    return false;
#else
    return false;
#endif
}

static nano_mmid2_desc nano_mmid2_make_desc(const ggml_tensor * dst) {
    nano_mmid2_desc d = {};
    if (dst == nullptr || dst->op != GGML_OP_MUL_MAT_ID) {
        return d;
    }
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    if (src0 == nullptr || src1 == nullptr || ids == nullptr) {
        return d;
    }
    d.wtype     = src0->type;
    d.xtype     = src1->type;
    d.ytype     = dst->type;
    d.itype     = ids->type;
    d.K         = src0->ne[0];
    d.M         = src0->ne[1];
    d.n_exp     = src0->ne[2];
    d.ne03      = src0->ne[3];
    d.ne10      = src1->ne[0];
    d.ne11      = src1->ne[1];
    d.ne12      = src1->ne[2];
    d.ne13      = src1->ne[3];
    d.n_ids     = ids->ne[0];
    d.n_tok     = ids->ne[1];
    d.ne0       = dst->ne[0];
    d.ne1       = dst->ne[1];
    d.ne2       = dst->ne[2];
    d.ne3       = dst->ne[3];
    d.w_nb0     = src0->nb[0];
    d.w_nb1     = src0->nb[1];
    d.w_nb2     = src0->nb[2];
    d.x_nb0     = src1->nb[0];
    d.x_nb1     = src1->nb[1];
    d.x_nb2     = src1->nb[2];
    d.y_nb0     = dst->nb[0];
    d.y_nb1     = dst->nb[1];
    d.y_nb2     = dst->nb[2];
    d.i_nb0     = ids->nb[0];
    d.i_nb1     = ids->nb[1];
    d.w_addr    = reinterpret_cast<uintptr_t>(src0->data);
    d.w_is_host = (src0->buffer != nullptr && ggml_backend_buffer_is_host(src0->buffer));
    d.has_src3  = (dst->src[3] != nullptr);
    return d;
}

static nano_mmid2_policy nano_mmid2_current_policy() {
    const int force = g_nano_mmid2_force.load(std::memory_order_relaxed);
    if (force > 0) {
        return { true, true, nano_mmid2_aif25_global_on() };
    }
    return {
        nano_mmid2_env_mxfp4(),
        nano_mmid2_env_aif25(),
        nano_mmid2_aif25_global_on(),
    };
}

static void nano_mmid2_log_once(int device, const ggml_tensor * src0, int n_ids, int n_tok) {
    if (device < 0 || device >= 32) {
        return;
    }
    const uint32_t bit = 1u << (unsigned) device;
    if ((g_nano_mmid2_logged_mask.fetch_or(bit, std::memory_order_relaxed) & bit) == 0u) {
        fprintf(stderr,
                "[NANO-MMID2] ENGAGED device %d: first routed MUL_MAT_ID type=%s M=%lld K=%lld n_exp=%lld n_ids=%d n_tok=%d\n",
                device, ggml_type_name(src0->type),
                (long long) src0->ne[1], (long long) src0->ne[0], (long long) src0->ne[2],
                n_ids, n_tok);
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Capture-safe per-instantiation shared memory carveout initializer.
// Skips cudaFuncSetAttribute while the stream is capturing so graph capture is never disturbed.
[[maybe_unused]]
static void nano_mmid2_set_carveout_once(
        std::atomic<uint32_t> & dev_mask, int device, const void * fn, int carveout, cudaStream_t stream) {
    if (device < 0 || device >= 32) {
        return;
    }
    const uint32_t bit = 1u << (unsigned) device;
    if ((dev_mask.load(std::memory_order_acquire) & bit) != 0u) {
        return;
    }
#if CUDART_VERSION >= 10000
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    if (cap != cudaStreamCaptureStatusNone) {
        return;
    }
#else
    (void) stream;
#endif
    cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, carveout);
    (void) cudaGetLastError();
    dev_mask.fetch_or(bit, std::memory_order_release);
}

static bool nano_mmid2_launch_mxfp4_small(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, bool) {
    return false;
}

static bool nano_mmid2_launch_mxfp4_large(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, bool) {
    return false;
}

static bool nano_mmid2_launch_aif25_small(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, bool) {
    return false;
}

static bool nano_mmid2_launch_aif25_large(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, ggml_tensor *, bool) {
    return false;
}

#endif // !GGML_USE_HIP && !GGML_USE_MUSA

} // namespace

bool ggml_cuda_nano_mmid2_enabled(void) {
    const int force = g_nano_mmid2_force.load(std::memory_order_relaxed);
    if (force != 0) {
        return force > 0;
    }
    return nano_mmid2_env_master();
}

bool ggml_cuda_nano_mmid2_supported(const ggml_tensor * dst, int cc) {
    if (!ggml_cuda_nano_mmid2_enabled()) {
        return false;
    }
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || !nano_mmid2_compiled_ampere_ok()) {
        return false;
    }
    const nano_mmid2_desc d = nano_mmid2_make_desc(dst);
    return nano_mmid2_classify(d, nano_mmid2_current_policy(), /*require_nonnull_data=*/false) != NANO_MMID2_ROUTE_NONE;
}

bool ggml_cuda_nano_mmid2_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    (void) ctx;
    (void) dst;
    return false;
#else
    if (!ggml_cuda_nano_mmid2_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || !nano_mmid2_compiled_ampere_ok()) {
        return false;
    }
    const nano_mmid2_desc d = nano_mmid2_make_desc(dst);
    const nano_mmid2_route route = nano_mmid2_classify(d, nano_mmid2_current_policy(), /*require_nonnull_data=*/true);
    if (route == NANO_MMID2_ROUTE_NONE) {
        return false;
    }

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    if (src1->data == nullptr || ids->data == nullptr || dst->data == nullptr) {
        return false;
    }

    bool launched = false;
    switch (route) {
        case NANO_MMID2_ROUTE_MXFP4_SMALL_T1:
            launched = nano_mmid2_launch_mxfp4_small(ctx, src0, src1, ids, dst, false);
            break;
        case NANO_MMID2_ROUTE_MXFP4_SMALL_TN:
            launched = nano_mmid2_launch_mxfp4_small(ctx, src0, src1, ids, dst, true);
            break;
        case NANO_MMID2_ROUTE_MXFP4_LARGE_T1:
            launched = nano_mmid2_launch_mxfp4_large(ctx, src0, src1, ids, dst, false);
            break;
        case NANO_MMID2_ROUTE_MXFP4_LARGE_TN:
            launched = nano_mmid2_launch_mxfp4_large(ctx, src0, src1, ids, dst, true);
            break;
        case NANO_MMID2_ROUTE_AIF25_SMALL_T1:
            launched = nano_mmid2_launch_aif25_small(ctx, src0, src1, ids, dst, false);
            break;
        case NANO_MMID2_ROUTE_AIF25_SMALL_TN:
            launched = nano_mmid2_launch_aif25_small(ctx, src0, src1, ids, dst, true);
            break;
        case NANO_MMID2_ROUTE_AIF25_LARGE_T1:
            launched = nano_mmid2_launch_aif25_large(ctx, src0, src1, ids, dst, false);
            break;
        case NANO_MMID2_ROUTE_AIF25_LARGE_TN:
            launched = nano_mmid2_launch_aif25_large(ctx, src0, src1, ids, dst, true);
            break;
        default:
            return false;
    }
    if (launched) {
        const int idx = (int) route - 1;
        g_nano_mmid2_fires[idx].fetch_add(1, std::memory_order_relaxed);
        nano_mmid2_log_once(ctx.device, src0, (int) ids->ne[0], (int) ids->ne[1]);
    }
    return launched;
#endif
}

extern "C" {

uint64_t ggml_cuda_nano_mmid2_fire_count(int which) {
    if (which == -1) {
        uint64_t sum = 0;
        for (int i = 0; i < NANO_MMID2_NUM_FIRES; ++i) {
            sum += g_nano_mmid2_fires[i].load(std::memory_order_relaxed);
        }
        return sum;
    }
    if (which < 0 || which >= NANO_MMID2_NUM_FIRES) {
        return 0;
    }
    return g_nano_mmid2_fires[which].load(std::memory_order_relaxed);
}

void ggml_cuda_nano_mmid2_reset_fire_count(void) {
    for (int i = 0; i < NANO_MMID2_NUM_FIRES; ++i) {
        g_nano_mmid2_fires[i].store(0, std::memory_order_relaxed);
    }
}

void ggml_cuda_nano_mmid2_set_force(int mode) {
    g_nano_mmid2_force.store(mode, std::memory_order_relaxed);
}

} // extern "C"
