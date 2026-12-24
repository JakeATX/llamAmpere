// [NANO-RELU-PREP] Opt-in fused clamped squared-ReLU (SCALE(1/L) -> TANH -> SCALE(L) -> RELU -> SQR)
// with inline 1-warp-per-256 AI65 S128_256 activation prep into ctx.ai_prep_cache when consumed by
// an AI65NL matmul (shared experts + dense FFN in Mistral 5 Nano).
// Controlled by GGML_CUDA_NANO_RELU_SQR_PREP=1 (default OFF).
//
// Bit-exact vs unfused 5-op chain + k_act_s128_rot256 on int/v093-surge (NaN -> 0.0f; reconcile
// NaN semantics with chain.cu if dfa2ba901 merges).
// Exact in-place safe (src == dst): no __restrict__ on src/dst, no add_alloc_dep needed.
// CUDA-graph safe: zero scratch allocation during capture, zero memset, zero host sync.

#include "nano-relu-prep.cuh"
#include "nano-s128-prep.cuh"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

static constexpr int NANO_RELU_PREP_BLOCK = 256;

static std::atomic<int>      g_nano_relu_prep_logged[GGML_CUDA_MAX_DEVICES];
static std::atomic<int>      g_nano_relu_prep_s128_logged[GGML_CUDA_MAX_DEVICES];
static std::atomic<uint64_t> g_nrp_cnt_s128{0};
static std::atomic<uint64_t> g_nrp_cnt_vec4{0};
static std::atomic<uint64_t> g_nrp_cnt_scalar{0};
static std::atomic<bool>     g_nrp_atexit_reg{false};

static void nrp_log_stats() {
    static std::atomic<bool> logged{false};
    if (logged.exchange(true, std::memory_order_relaxed)) {
        return;
    }
    const uint64_t s128   = g_nrp_cnt_s128.load(std::memory_order_relaxed);
    const uint64_t vec4   = g_nrp_cnt_vec4.load(std::memory_order_relaxed);
    const uint64_t scalar = g_nrp_cnt_scalar.load(std::memory_order_relaxed);
    std::fprintf(stderr,
        "[NANO-RELU-PREP] STATS total=%llu s128=%llu vec4=%llu scalar=%llu\n",
        (unsigned long long) (s128 + vec4 + scalar),
        (unsigned long long) s128,
        (unsigned long long) vec4,
        (unsigned long long) scalar);
    std::fflush(stderr);
}

static inline void nrp_register_atexit() {
    if (!g_nrp_atexit_reg.exchange(true, std::memory_order_relaxed)) {
        std::atexit(nrp_log_stats);
    }
}

static inline void nrp_init_logged() {
    static std::atomic<bool> init{false};
    if (!init.exchange(true, std::memory_order_relaxed)) {
        for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
            g_nano_relu_prep_logged[d].store(-1, std::memory_order_relaxed);
            g_nano_relu_prep_s128_logged[d].store(-1, std::memory_order_relaxed);
        }
    }
}

static bool nrp_is_local_cuda(const ggml_backend_cuda_context & ctx, const ggml_tensor * t) {
    if (t == nullptr || t->data == nullptr) {
        return false;
    }
    if (((uintptr_t) t->data % sizeof(float)) != 0) {
        return false;
    }
    const ggml_tensor * root = ggml_cuda_nano_relu_prep_view_root(t);
    if (root == nullptr || root->buffer == nullptr) {
        return false;
    }
    return ggml_backend_buffer_get_type(root->buffer) == ggml_backend_cuda_buffer_type(ctx.device);
}

static bool nrp_alias_safe(const ggml_tensor * src, const ggml_tensor * dst) {
    if (src == nullptr || dst == nullptr || src->data == nullptr || dst->data == nullptr) {
        return false;
    }
    const uintptr_t s0 = (uintptr_t) src->data;
    const uintptr_t d0 = (uintptr_t) dst->data;
    const size_t    sn = ggml_nbytes(src);
    const size_t    dn = ggml_nbytes(dst);
    if (sn == 0 || dn == 0 || s0 > UINTPTR_MAX - sn || d0 > UINTPTR_MAX - dn) {
        return false;
    }
    // Exact in-place aliasing is safe because each lane reads src[i] before writing dst[i].
    if (s0 == d0 && sn == dn) {
        return true;
    }
    return !(s0 < d0 + dn && d0 < s0 + sn);
}

static __device__ __forceinline__ float nrp_relu_softcap_sqr_f32(float x, float inv_cap, float cap) {
    // !(x > 0.0f) handles x <= 0.0f, -0.0f, and NaN identically to scale -> tanh -> scale -> relu -> sqr.
    if (!(x > 0.0f)) {
        return 0.0f;
    }
    const float t = __fmul_rn(tanhf(__fmul_rn(x, inv_cap)), cap);
    return __fmul_rn(t, t);
}

// No __restrict__ on src/dst: exact in-place aliasing (src == dst) is the common path.
static __global__ void __launch_bounds__(NANO_RELU_PREP_BLOCK, 4)
k_nano_relu_softcap_sqr_vec4(const float4 * src,
                             float4       * dst,
                             const float    inv_cap,
                             const float    cap,
                             const int64_t  n4) {
    const int64_t i = (int64_t) blockIdx.x * NANO_RELU_PREP_BLOCK + threadIdx.x;
    if (i >= n4) {
        return;
    }
    const float4 v = src[i];
    float4 o;
    o.x = nrp_relu_softcap_sqr_f32(v.x, inv_cap, cap);
    o.y = nrp_relu_softcap_sqr_f32(v.y, inv_cap, cap);
    o.z = nrp_relu_softcap_sqr_f32(v.z, inv_cap, cap);
    o.w = nrp_relu_softcap_sqr_f32(v.w, inv_cap, cap);
    dst[i] = o;
}

static __global__ void __launch_bounds__(NANO_RELU_PREP_BLOCK, 4)
k_nano_relu_softcap_sqr_scalar(const float * src,
                               float       * dst,
                               const float   inv_cap,
                               const float   cap,
                               const int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * NANO_RELU_PREP_BLOCK + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = nrp_relu_softcap_sqr_f32(src[i], inv_cap, cap);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
template <bool ALIGNED16, bool QPTX>
static __global__ void __launch_bounds__(256)
k_nano_relu_softcap_sqr_s128(const float  * src,
                             float        * dst,
                             int8_t       * __restrict__ Xq,
                             float        * __restrict__ Xs,
                             const float                 inv_cap,
                             const float                 cap,
                             const int                   K,
                             const int                   T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int nblocks = K >> 8;
    const int tid     = (int) threadIdx.x;
    const int lane    = tid & 31;
    const int g_warp  = (int) blockIdx.x * ((int) blockDim.x >> 5) + (tid >> 5);
    if (g_warp >= T * nblocks) {
        return;
    }
    const int tok = g_warp / nblocks;
    const int blk = g_warp - tok * nblocks;
    const int64_t x_base = (int64_t) tok * K + (int64_t) blk * 256 + lane * 8;

    float4 f0, f1;
    if constexpr (ALIGNED16) {
        f0 = *reinterpret_cast<const float4 *>(src + x_base);
        f1 = *reinterpret_cast<const float4 *>(src + x_base + 4);
    } else {
        f0 = make_float4(src[x_base + 0], src[x_base + 1], src[x_base + 2], src[x_base + 3]);
        f1 = make_float4(src[x_base + 4], src[x_base + 5], src[x_base + 6], src[x_base + 7]);
    }

    float y[8];
    y[0] = nrp_relu_softcap_sqr_f32(f0.x, inv_cap, cap);
    y[1] = nrp_relu_softcap_sqr_f32(f0.y, inv_cap, cap);
    y[2] = nrp_relu_softcap_sqr_f32(f0.z, inv_cap, cap);
    y[3] = nrp_relu_softcap_sqr_f32(f0.w, inv_cap, cap);
    y[4] = nrp_relu_softcap_sqr_f32(f1.x, inv_cap, cap);
    y[5] = nrp_relu_softcap_sqr_f32(f1.y, inv_cap, cap);
    y[6] = nrp_relu_softcap_sqr_f32(f1.z, inv_cap, cap);
    y[7] = nrp_relu_softcap_sqr_f32(f1.w, inv_cap, cap);

    if constexpr (ALIGNED16) {
        *reinterpret_cast<float4 *>(dst + x_base)     = make_float4(y[0], y[1], y[2], y[3]);
        *reinterpret_cast<float4 *>(dst + x_base + 4) = make_float4(y[4], y[5], y[6], y[7]);
    } else {
        dst[x_base + 0] = y[0]; dst[x_base + 1] = y[1]; dst[x_base + 2] = y[2]; dst[x_base + 3] = y[3];
        dst[x_base + 4] = y[4]; dst[x_base + 5] = y[5]; dst[x_base + 6] = y[6]; dst[x_base + 7] = y[7];
    }

    nano_s128_rot256_quant_warp<QPTX>(y, Xq, Xs, K, tok, blk, lane);
#else
    GGML_UNUSED_VARS(src, dst, Xq, Xs, inv_cap, cap, K, T);
#endif
}
#endif

} // namespace

bool ggml_cuda_nano_relu_prep_enabled() {
    static const bool on = ggml_cuda_nano_relu_prep_parse_env(getenv("GGML_CUDA_NANO_RELU_SQR_PREP"));
    return on;
}

int ggml_cuda_try_fuse_nano_relu_prep(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_nano_relu_prep_enabled()) {
        return 0;
    }
    if (ctx.curr_stream_no != 0 || !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }

    ggml_cuda_nano_relu_prep_match m;
    const int n_nodes = ggml_cuda_match_nano_relu_prep(cgraph, i, m);
    if (n_nodes != 5) {
        return 0;
    }
    if (!nrp_is_local_cuda(ctx, m.src) || !nrp_is_local_cuda(ctx, m.dst) || !nrp_alias_safe(m.src, m.dst)) {
        return 0;
    }

    const float * src_p = (const float *) m.src->data;
    float       * dst_p = (float       *) m.dst->data;
    const bool aligned16 = (((uintptr_t) src_p | (uintptr_t) dst_p) & 15u) == 0u;
    cudaStream_t stream  = ctx.stream();

    int8_t * Xq = nullptr;
    float  * Xs = nullptr;
    bool emit_s128 = false;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (m.ne0 > 0 && (m.ne0 & 255) == 0 && m.n_rows >= 1 && m.n_rows <= 8 &&
            nano_s128_has_ai65nl_consumer(cgraph, i + n_nodes, m.dst, (int) m.n_rows, 16)) {
        emit_s128 = nano_s128_reserve_prep_cache(ctx, m.dst, (int) m.n_rows, (int) m.ne0, Xq, Xs);
    }
#endif

    nrp_register_atexit();
    nrp_init_logged();
    if (ctx.device >= 0 && ctx.device < GGML_CUDA_MAX_DEVICES) {
        if (ggml_log_once(g_nano_relu_prep_logged[ctx.device])) {
            GGML_LOG_INFO("%s: [NANO-RELU-PREP] GGML_CUDA_NANO_RELU_SQR_PREP=1 ENGAGED on CUDA%d (K=%lld, T=%lld, cap=%.1f, s128=%d)\n",
                    __func__, ctx.device, (long long) m.ne0, (long long) m.n_rows, m.cap, (int) emit_s128);
        }
        if (emit_s128 && ggml_log_once(g_nano_relu_prep_s128_logged[ctx.device])) {
            GGML_LOG_INFO("%s: [NANO-RELU-PREP] S128 ENGAGED on CUDA%d (K=%lld, T=%lld, cap=%.1f)\n",
                    __func__, ctx.device, (long long) m.ne0, (long long) m.n_rows, m.cap);
        }
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (emit_s128) {
        const int K         = (int) m.ne0;
        const int T         = (int) m.n_rows;
        const int tot_warps = T * (K >> 8);
        const int nthr      = (tot_warps <= 82) ? 32 : 256;
        const int w_cta     = nthr >> 5;
        const int blocks    = (tot_warps + w_cta - 1) / w_cta;
        const bool qptx     = ggml_cuda_amp_qptx_on();
        if (qptx) {
            if (aligned16) {
                k_nano_relu_softcap_sqr_s128<true,  true ><<<blocks, nthr, 0, stream>>>(src_p, dst_p, Xq, Xs, m.inv_cap, m.cap, K, T);
            } else {
                k_nano_relu_softcap_sqr_s128<false, true ><<<blocks, nthr, 0, stream>>>(src_p, dst_p, Xq, Xs, m.inv_cap, m.cap, K, T);
            }
        } else {
            if (aligned16) {
                k_nano_relu_softcap_sqr_s128<true,  false><<<blocks, nthr, 0, stream>>>(src_p, dst_p, Xq, Xs, m.inv_cap, m.cap, K, T);
            } else {
                k_nano_relu_softcap_sqr_s128<false, false><<<blocks, nthr, 0, stream>>>(src_p, dst_p, Xq, Xs, m.inv_cap, m.cap, K, T);
            }
        }
        CUDA_CHECK(cudaGetLastError());
        ctx.fusion_stats.ai_prep_runs++;
        g_nrp_cnt_s128.fetch_add(1, std::memory_order_relaxed);
        return n_nodes - 1;
    }
#endif

    if (aligned16 && (m.n_elems % 4) == 0) {
        const int64_t n4      = m.n_elems / 4;
        const int64_t nblocks = (n4 + NANO_RELU_PREP_BLOCK - 1) / NANO_RELU_PREP_BLOCK;
        k_nano_relu_softcap_sqr_vec4<<<(unsigned int) nblocks, NANO_RELU_PREP_BLOCK, 0, stream>>>(
                (const float4 *) src_p, (float4 *) dst_p, m.inv_cap, m.cap, n4);
        g_nrp_cnt_vec4.fetch_add(1, std::memory_order_relaxed);
    } else {
        const int64_t nblocks = (m.n_elems + NANO_RELU_PREP_BLOCK - 1) / NANO_RELU_PREP_BLOCK;
        k_nano_relu_softcap_sqr_scalar<<<(unsigned int) nblocks, NANO_RELU_PREP_BLOCK, 0, stream>>>(
                src_p, dst_p, m.inv_cap, m.cap, m.n_elems);
        g_nrp_cnt_scalar.fetch_add(1, std::memory_order_relaxed);
    }
    CUDA_CHECK(cudaGetLastError());
    return n_nodes - 1;
}
