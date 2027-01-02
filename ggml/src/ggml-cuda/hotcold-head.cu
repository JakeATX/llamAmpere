// [Q4-HOTCOLD-HEAD] 2-Stage Exact Lazy-Exit Split Hot/Cold AI65NL Output Head
// (GGML_CUDA_Q4_HOTCOLD_HEAD=0|1|2, default 0).
//   Mode 1: zero-reencode bit-exact row permutation of AI65NL output.weight into [hot_slabs | cold_slabs_sorted],
//           scoring hot slabs first, checking an outward-rounded subspace Cauchy-Schwarz bound per cold slab,
//           and executing a persistent worker grid only on unpruned cold slabs (0 cold HBM reads on lazy exit).
//   Mode 2: keeps hot slabs in AI65NL (6.625 bpw) and compresses cold slabs into OUTCOLD (2.125 bpw, -67.9%
//           cold tail size) in the exact same rotated H256/H128 basis, sharing activation prep.

#include "hotcold-head.cuh"
#include "hotcold-head-ref.h"
#include "cuda-capture-safe-symbol.cuh"
#include "ai65-verify-fast.cuh"
#include "ai65-coop128.cuh"
#include "../ggml-ai65nl.h"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

bool g_ggml_cuda_hotcold_head_on = false;

namespace {

static constexpr int HC_MAX_T        = 8;
static constexpr int HC_MAX_R        = 16;
static constexpr int HC_AI65_LUT_B   = 4096;
static constexpr int HC_AI65_UNIT_B  = 1696;
static constexpr int HC_OUTCOLD_UNIT = 544;

struct hc_counters {
    unsigned long long calls;
    unsigned long long cols;
    unsigned long long cold_slabs_total;
    unsigned long long cold_slabs_kept;
    unsigned long long lazy_exit_calls;
};

struct hc_entry {
    const ggml_tensor * t      = nullptr;
    int                 device = 0;
    int                 mode   = 1;     // 1 = AI65NL lazy-exit, 2 = OUTCOLD 2-bit tail
    int64_t             K      = 0;
    int64_t             M      = 0;
    int64_t             N_hot  = 0;
    int64_t             N_cold = 0;
    int                 n_hot_slabs  = 0;
    int                 n_cold_slabs = 0;
    int                 top_k  = 20;
    float               delta  = 26.25f;
    int                 R      = 1;

    const uint8_t * w_hot  = nullptr;
    const uint8_t * w_cold = nullptr;
    ggml_backend_buffer_t own_buf = nullptr;

    // Host permutation tables (for init_draft_vocab / draft_vocab_refresh compatibility)
    std::vector<int32_t> perm_to_tok; // [M]
    std::vector<int32_t> tok_to_perm; // [M]

    // Single contiguous device allocation for all screening & permutation metadata
    void          * meta_dev       = nullptr;
    const int32_t * d_hot_tok      = nullptr; // [N_hot]
    const int32_t * d_cold_tok     = nullptr; // [N_cold]
    const int32_t * d_perm_to_tok  = nullptr; // [M]
    const float   * d_Q_rot        = nullptr; // [R * K]
    const void    * d_cold_alpha   = nullptr; // float[N_cold] if R==1 else uint16_t[N_cold * R]
    const float   * d_cold_alnorm  = nullptr; // [N_cold] if R>=1
    const float   * d_cold_delta   = nullptr; // [N_cold] if R>1
    const float   * d_cold_rho     = nullptr; // [N_cold]
    const float   * d_cold_fma     = nullptr; // [N_cold]
};

static std::mutex              g_hc_mutex;
static std::vector<hc_entry *> g_hc;
static hc_counters           * g_hc_cnt    = nullptr;
static bool                    g_hc_atexit = false;

static const hc_entry * hc_find(const ggml_tensor * w) {
    if (w == nullptr) {
        return nullptr;
    }
    const ggml_tensor * root = w->view_src ? w->view_src : w;
    std::lock_guard<std::mutex> lock(g_hc_mutex);
    for (const hc_entry * e : g_hc) {
        if (e->t == root) {
            return e;
        }
    }
    return nullptr;
}

static void hc_print_stats() {
    const hc_counters * c = g_hc_cnt;
    if (c == nullptr || c->calls == 0) {
        return;
    }
    const double slab_skip_pct = c->cold_slabs_total > 0
        ? 100.0 * (double) (c->cold_slabs_total - c->cold_slabs_kept) / (double) c->cold_slabs_total
        : 0.0;
    const double lazy_pct = 100.0 * (double) c->lazy_exit_calls / (double) c->calls;
    GGML_LOG_INFO("[Q4-HOTCOLD-HEAD] stats: %llu calls (%llu cols), cold_slabs_skipped=%llu/%llu (%.2f%%), "
                  "full_lazy_exit=%llu/%llu (%.2f%%)\n",
                  c->calls, c->cols,
                  c->cold_slabs_total > c->cold_slabs_kept ? (c->cold_slabs_total - c->cold_slabs_kept) : 0ull,
                  c->cold_slabs_total, slab_skip_pct,
                  c->lazy_exit_calls, c->calls, lazy_pct);
}

static void hc_free_entry(hc_entry * e) {
    if (!e) {
        return;
    }
    if (e->meta_dev) {
        ggml_cuda_set_device(e->device);
        (void) cudaFree(e->meta_dev);
        e->meta_dev = nullptr;
    }
    if (e->own_buf) {
        ggml_backend_buffer_free(e->own_buf);
        e->own_buf = nullptr;
    }
    delete e;
}

} // namespace

static bool hc_touches(const ggml_tensor * node) {
    if (!g_ggml_cuda_hotcold_head_on || node == nullptr) {
        return false;
    }
    if (hc_find(node) != nullptr) {
        return true;
    }
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (node->src[i] && hc_find(node->src[i]) != nullptr) {
            return true;
        }
    }
    return false;
}

bool ggml_cuda_hotcold_head_touches(const ggml_tensor * node) {
    return ggml_cuda_outcold_touches(node) || hc_touches(node);
}

ggml_cuda_hotcold_stats ggml_cuda_hotcold_head_get_stats() {
    ggml_cuda_hotcold_stats s{};
    if (g_hc_cnt) {
        s.calls            = g_hc_cnt->calls;
        s.cols             = g_hc_cnt->cols;
        s.cold_slabs_total = g_hc_cnt->cold_slabs_total;
        s.cold_slabs_kept  = g_hc_cnt->cold_slabs_kept;
        s.lazy_exit_calls  = g_hc_cnt->lazy_exit_calls;
    }
    return s;
}

void ggml_cuda_hotcold_head_reset_stats() {
    if (g_hc_cnt) {
        memset(g_hc_cnt, 0, sizeof(hc_counters));
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

static __device__ __align__(16) const uint16_t d_hc_pair_lut_u16[2048] = AI65NL_PAIR_LUT_U16_INIT;

// 256-entry LUT mapping 4 packed 2-bit OUTCOLD codes (byte) -> 4 packed int8 levels {-106,-32,32,106}.
static const uint32_t * hc_outcold_lut256_host() {
    static const uint32_t * lut = []() {
        static uint32_t tbl[256];
        for (int b = 0; b < 256; ++b) {
            tbl[b] = hotcold::outcold_pack_byte_s8x4((uint8_t) b);
        }
        return tbl;
    }();
    return lut;
}

static __device__ __align__(16) uint32_t d_outcold_q2_lut[256];
static std::mutex              g_outcold_lut_mu;
static std::atomic<uint32_t>   g_outcold_lut_uploaded{0};

static void ensure_outcold_lut(int device) {
    const uint32_t bit = (device >= 0 && device < 32) ? (1u << device) : 0u;
    if (bit != 0u && (g_outcold_lut_uploaded.load(std::memory_order_acquire) & bit) != 0u) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_outcold_lut_mu);
    if (bit != 0u && (g_outcold_lut_uploaded.load(std::memory_order_relaxed) & bit) != 0u) {
        return;
    }
    ggml_cuda_set_device(device);
    CUDA_CHECK(ggml_cuda_capture_safe_memcpy_to_symbol(
            d_outcold_q2_lut, hc_outcold_lut256_host(), 256 * sizeof(uint32_t)));
    if (bit != 0u) {
        g_outcold_lut_uploaded.fetch_or(bit, std::memory_order_release);
    }
}

static int hc_env_int(const char * name, int def) {
    const char * e = std::getenv(name);
    return (e != nullptr && e[0] != '\0') ? std::atoi(e) : def;
}

static int64_t hc_env_i64(const char * name, int64_t def) {
    const char * e = std::getenv(name);
    if (!e || !*e) {
        return def;
    }
    return std::max<int64_t>(0, (int64_t) std::atoll(e));
}

static __device__ __forceinline__ uint64_t hc_l2_evict_first() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

static __device__ __forceinline__ uint16_t hc_ld_na_ef_u16(const uint16_t * p, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint16_t v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
        : "=h"(v) : "l"(p), "l"(policy));
    return v;
#else
    (void) policy;
    return *p;
#endif
}

static __device__ __forceinline__ uint32_t hc_ld_na_ef_u32(const uint32_t * p, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.b32 %0, [%1], %2;"
        : "=r"(v) : "l"(p), "l"(policy));
    return v;
#else
    (void) policy;
    return *p;
#endif
}

static __device__ __forceinline__ void hc_cp_async16_ef(void * smem, const void * gmem, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = (uint32_t) __cvta_generic_to_shared(smem);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) policy;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
        :: "r"(dst), "l"(gmem) : "memory");
#else
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
        :: "r"(dst), "l"(gmem), "l"(policy) : "memory");
#endif
#else
    (void) policy;
    *reinterpret_cast<uint4 *>(smem) = *reinterpret_cast<const uint4 *>(gmem);
#endif
}

static __device__ __forceinline__ void hc_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

template <int N>
static __device__ __forceinline__ void hc_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}

static __device__ __forceinline__ void hc_load_xq_perm64(
        const int8_t * __restrict__ Xq_u,
        int h,
        uint32_t (&xq)[16]) {
    const uint4 * const p = reinterpret_cast<const uint4 *>(Xq_u) + h;
    const uint4 v0 = __ldg(p + 0);
    const uint4 v1 = __ldg(p + 2);
    const uint4 v2 = __ldg(p + 4);
    const uint4 v3 = __ldg(p + 6);
    xq[ 0] = v0.x; xq[ 1] = v1.x; xq[ 2] = v2.x; xq[ 3] = v3.x;
    xq[ 4] = v0.y; xq[ 5] = v1.y; xq[ 6] = v2.y; xq[ 7] = v3.y;
    xq[ 8] = v0.z; xq[ 9] = v1.z; xq[10] = v2.z; xq[11] = v3.z;
    xq[12] = v0.w; xq[13] = v1.w; xq[14] = v2.w; xq[15] = v3.w;
}

template <int Q>
static __device__ __forceinline__ uint32_t hc_extract_reg26(const uint32_t (&w)[13]) {
    constexpr int bit = Q * 26;
    constexpr int wi  = bit >> 5;
    constexpr int bo  = bit & 31;
    if constexpr (bo == 0) {
        return w[wi];
    } else if constexpr (bo <= 6) {
        return w[wi] >> bo;
    } else {
        return __funnelshift_r(w[wi], w[wi + 1], bo);
    }
}

static __device__ __forceinline__ uint32_t hc_apply_sign_4x_s8(uint32_t p0123, uint32_t bits26) {
    const uint32_t s4   = ((bits26 >> 11) & 0x3u) | ((bits26 >> 22) & 0xCu);
    const uint32_t add4 = (s4 * 0x00204081u) & 0x01010101u;
    return (p0123 ^ (add4 * 255u)) + add4;
}

template <int Q>
static __device__ __forceinline__ void hc_dp4a_quad_step_1(
        const uint32_t (&w)[13],
        const uint16_t * __restrict__ s_lut_u16,
        const uint32_t (&xq)[16],
        int & acc_i) {
    const uint32_t bits26 = hc_extract_reg26<Q>(w);
    const uint32_t p01    = (uint32_t) s_lut_u16[bits26 & 0x7FFu];
    const uint32_t p23    = (uint32_t) s_lut_u16[(bits26 >> 13) & 0x7FFu];
    const uint32_t p0123  = __byte_perm(p01, p23, 0x5410u);
    const uint32_t w0123  = hc_apply_sign_4x_s8(p0123, bits26);
    acc_i = ggml_cuda_dp4a((int) w0123, (int) xq[Q], acc_i);
}

template <size_t... Qs>
static __device__ __forceinline__ void hc_dp4a_quads_1(
        const uint32_t (&w)[13],
        const uint16_t * __restrict__ s_lut_u16,
        const uint32_t (&xq)[16],
        int & acc_i,
        std::index_sequence<Qs...>) {
    (hc_dp4a_quad_step_1<(int) Qs>(w, s_lut_u16, xq, acc_i), ...);
}

static __device__ __forceinline__ float hc_unit_dot_dp4a_ef(
        const uint8_t  * __restrict__ unit_ptr,
        const uint16_t * __restrict__ s_lut_u16,
        const uint32_t (&xq)[16],
        float dx,
        int h,
        int m,
        int unit_odd,
        uint64_t pol) {
    const size_t d_off = unit_odd ? 0u  : 1664u;
    const size_t w_off = unit_odd ? 32u : 0u;

    const uint16_t d_bits = hc_ld_na_ef_u16(reinterpret_cast<const uint16_t *>(unit_ptr + d_off) + m, pol);
    const uint32_t * const words_hm = reinterpret_cast<const uint32_t *>(unit_ptr + w_off) + h * (13 * 16) + m;

    uint32_t w[13];
#pragma unroll
    for (int i = 0; i < 13; ++i) {
        w[i] = hc_ld_na_ef_u32(words_hm + i * 16, pol);
    }

    int acc_i = 0;
    hc_dp4a_quads_1(w, s_lut_u16, xq, acc_i, std::make_index_sequence<16>{});
    return __int2float_rn(acc_i) * (__half2float(__ushort_as_half(d_bits)) * dx);
}

struct hc_JOffs {
    int sw_i0, sw_i1, bo0;
    int sw_i2, sw_i3, bo2;
};

static __device__ __forceinline__ hc_JOffs hc_make_j_offs(int jh, int g, int t) {
    const int p0   = jh * 16 + 2 * t;
    const int p2   = p0 + 8;
    const int bit0 = p0 * 13;
    const int wi0  = bit0 >> 5;
    const int bo0  = bit0 & 31;
    const int wi1  = (wi0 < 12) ? (wi0 + 1) : 12;
    const int bit2 = p2 * 13;
    const int wi2  = bit2 >> 5;
    const int bo2  = bit2 & 31;
    const int wi3  = (wi2 < 12) ? (wi2 + 1) : 12;
    return { wi0 * 16 + g, wi1 * 16 + g, bo0, wi2 * 16 + g, wi3 * 16 + g, bo2 };
}

static __device__ __forceinline__ uint32_t hc_decode_2pairs_smem(
        const uint32_t * __restrict__ sw,
        const uint16_t * __restrict__ s_lut,
        int idx0, int idx1, int bo) {
    const uint32_t bits26 = __funnelshift_r(sw[idx0], sw[idx1], bo);
    const uint32_t p01    = (uint32_t) s_lut[bits26 & 0x7FFu];
    const uint32_t p23    = (uint32_t) s_lut[(bits26 >> 13) & 0x7FFu];
    const uint32_t p0123  = __byte_perm(p01, p23, 0x5410u);
    return hc_apply_sign_4x_s8(p0123, bits26);
}

static __device__ __forceinline__ void hc_decode_a_frag_smem(
        const uint32_t * __restrict__ sw_half,
        const uint16_t * __restrict__ s_lut,
        const hc_JOffs & jo,
        uint32_t (&a)[4]) {
    a[0] = hc_decode_2pairs_smem(sw_half, s_lut, jo.sw_i0,     jo.sw_i1,     jo.bo0);
    a[1] = hc_decode_2pairs_smem(sw_half, s_lut, jo.sw_i0 + 8, jo.sw_i1 + 8, jo.bo0);
    a[2] = hc_decode_2pairs_smem(sw_half, s_lut, jo.sw_i2,     jo.sw_i3,     jo.bo2);
    a[3] = hc_decode_2pairs_smem(sw_half, s_lut, jo.sw_i2 + 8, jo.sw_i3 + 8, jo.bo2);
}

static __device__ __forceinline__ void hc_mma_s8_magic(
        int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, int magic) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(magic));
#else
    (void) d; (void) a; (void) b0; (void) b1; (void) magic;
#endif
}

static __device__ __forceinline__ void hc_mma_s8_acc(
        int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) d; (void) a; (void) b0; (void) b1;
#endif
}

// =================================================================================================
// Stage 1.5a: Scatter hot logits -> dst, compute exact lower-bound tau[T], and compute exact
// quantized x_eff subspace stats (z, z_norm, x_perp_norm, qx_perp_norm, x_eff_norm) from (Xq, Xs).
// Grid: T CTAs, 512 threads/CTA. Also zeroes *d_cnt on blockIdx.x == 0 && tid == 0.
// =================================================================================================
struct hc_x_stats {
    float tau[HC_MAX_T];
    float x_eff_norm[HC_MAX_T];
    float z_norm[HC_MAX_T];
    float x_perp_norm[HC_MAX_T];
    float qx_perp_norm[HC_MAX_T];
    float z[HC_MAX_T * HC_MAX_R];
};

static __global__ void __launch_bounds__(512) k_hc_prep_x_and_tau(
        const float   * __restrict__ y_hot,
        const int32_t * __restrict__ hot_tok,
        float         * __restrict__ dst,
        int64_t                      sd,
        int                          N_hot,
        int                          top_k,
        float                        delta,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        bool                         is_s256,
        int                          K,
        int                          R,
        const float   * __restrict__ Q_rot,
        hc_x_stats    * __restrict__ out_stats,
        int32_t       * __restrict__ d_cnt) {
    const int t    = (int) blockIdx.x;
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (t == 0 && tid == 0) {
        *d_cnt = 0;
    }

    const float * const yh = y_hot + (int64_t) t * N_hot;
    float       * const yt = dst   + (int64_t) t * sd;

    // 1. Scatter hot logits -> dst and find min/max/NaN
    float lmax = -INFINITY;
    float lmin =  INFINITY;
    int   lnan = 0;
    for (int i = tid; i < N_hot; i += 512) {
        const float v = yh[i];
        yt[hot_tok[i]] = v;
        if (isnan(v)) {
            lnan = 1;
        } else {
            if (v > lmax) lmax = v;
            if (v < lmin) lmin = v;
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
        lmin = fminf(lmin, __shfl_xor_sync(0xffffffffu, lmin, off));
        lnan |= __shfl_xor_sync(0xffffffffu, lnan, off);
    }

    __shared__ float    s_wmax[16], s_wmin[16];
    __shared__ int      s_wnan[16];
    __shared__ float    s_hi, s_lo, s_tau, s_step1, s_hi1, s_lo1, s_step2;
    __shared__ int      s_has_nan, s_need_fallback;
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_above, s_cnt_ge;

    if (lane == 0) {
        s_wmax[warp] = lmax;
        s_wmin[warp] = lmin;
        s_wnan[warp] = lnan;
    }
    __syncthreads();

    if (tid == 0) {
        float gmax = -INFINITY;
        float gmin =  INFINITY;
        int   gnan = 0;
        for (int w = 0; w < 16; ++w) {
            gnan |= s_wnan[w];
            if (s_wmax[w] > gmax) gmax = s_wmax[w];
            if (s_wmin[w] < gmin) gmin = s_wmin[w];
        }
        s_hi      = gmax;
        s_lo      = gmin;
        s_has_nan = gnan;
        if (gnan || !isfinite(gmax) || !isfinite(gmin)) {
            s_tau = -INFINITY;
        } else if (top_k <= 0) {
            // Mass mode: tau <= max - delta - eps
            s_tau = __fsub_rd(gmax, __fadd_ru(delta, __fmul_ru(1e-3f, 1.0f + fabsf(gmax))));
        } else if (top_k == 1 || top_k >= N_hot) {
            s_tau = (top_k == 1) ? gmax : -INFINITY;
        } else {
            const float span = __fsub_ru(gmax, gmin);
            s_step1 = (span > 0.0f) ? __fdiv_ru(span, 256.0f) : 0.0f;
            s_tau   = (span > 0.0f) ? gmin : gmax;
        }
    }
    if (tid < 256) {
        s_hist[tid] = 0u;
    }
    __syncthreads();

    // 2. Two-level 256-bin histogram for exact lower bound on K-th largest hot logit
    if (!s_has_nan && isfinite(s_hi) && isfinite(s_lo) && top_k > 1 && top_k < N_hot && s_step1 > 0.0f) {
        const float hi    = s_hi;
        const float step1 = s_step1;
        for (int i = tid; i < N_hot; i += 512) {
            const float v = yh[i];
            int b = (int) ((hi - v) / step1);
            b = max(0, min(255, b));
            const float elo = __fsub_rd(hi, __fmul_ru((float) (b + 1), step1));
            if (v < elo && b < 255) {
                b++;
            }
            atomicAdd(&s_hist[b], 1u);
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t cum = 0u;
            int b1 = 255;
            uint32_t prev_cum = 0u;
            for (int b = 0; b < 256; ++b) {
                const uint32_t c = s_hist[b];
                if (cum + c >= (uint32_t) top_k) {
                    b1 = b;
                    prev_cum = cum;
                    break;
                }
                cum += c;
            }
            const float lo1 = __fsub_rd(hi, __fmul_ru((float) (b1 + 1), step1));
            const float hi1 = (b1 == 0) ? hi : __fsub_rd(hi, __fmul_ru((float) b1, step1));
            s_lo1   = lo1;
            s_hi1   = hi1;
            s_above = prev_cum;
            const float span2 = __fsub_ru(hi1, lo1);
            s_step2 = (span2 > 0.0f) ? __fdiv_ru(span2, 256.0f) : 0.0f;
            s_tau   = lo1;
        }
        __syncthreads();
        if (tid < 256) {
            s_hist[tid] = 0u;
        }
        __syncthreads();

        if (s_step2 > 0.0f) {
            const float hi1   = s_hi1;
            const float lo1   = s_lo1;
            const float step2 = s_step2;
            for (int i = tid; i < N_hot; i += 512) {
                const float v = yh[i];
                if (v > hi1) {
                    atomicAdd(&s_hist[0], 1u);
                } else if (v >= lo1) {
                    int b = (int) ((hi1 - v) / step2);
                    b = max(0, min(255, b));
                    const float elo = __fsub_rd(hi1, __fmul_ru((float) (b + 1), step2));
                    if (v < elo && b < 255) {
                        b++;
                    }
                    atomicAdd(&s_hist[b], 1u);
                }
            }
            __syncthreads();

            if (tid == 0) {
                uint32_t cum = s_above;
                int b2 = 255;
                for (int b = 0; b < 256; ++b) {
                    cum += s_hist[b];
                    if (cum >= (uint32_t) top_k) {
                        b2 = b;
                        break;
                    }
                }
                s_tau    = __fsub_rd(hi1, __fmul_ru((float) (b2 + 1), step2));
                s_cnt_ge = 0u;
            }
            __syncthreads();

            // Self-verification guard: guarantee strictly count(yh >= s_tau) >= top_k
            const float tc = s_tau;
            uint32_t lc = 0u;
            for (int i = tid; i < N_hot; i += 512) {
                if (yh[i] >= tc) {
                    lc++;
                }
            }
            for (int off = 16; off > 0; off >>= 1) {
                lc += __shfl_xor_sync(0xffffffffu, lc, off);
            }
            if (lane == 0) {
                atomicAdd(&s_cnt_ge, lc);
            }
            __syncthreads();
            if (tid == 0) {
                s_need_fallback = (s_cnt_ge < (uint32_t) top_k) ? 1 : 0;
                if (s_need_fallback) {
                    s_tau    = s_lo1;
                    s_cnt_ge = 0u;
                }
            }
            __syncthreads();
            if (s_need_fallback) {
                const float tc2 = s_tau;
                uint32_t lc2 = 0u;
                for (int i = tid; i < N_hot; i += 512) {
                    if (yh[i] >= tc2) lc2++;
                }
                for (int off = 16; off > 0; off >>= 1) {
                    lc2 += __shfl_xor_sync(0xffffffffu, lc2, off);
                }
                if (lane == 0) atomicAdd(&s_cnt_ge, lc2);
                __syncthreads();
                if (tid == 0 && s_cnt_ge < (uint32_t) top_k) {
                    s_tau = -INFINITY;
                }
            }
        }
    }

    if (tid == 0) {
        out_stats->tau[t] = s_tau;
    }

    // 3. Exact x_eff statistics from quantized (Xq[t], Xs[t])
    const int nk_s = is_s256 ? (K >> 8) : (K >> 7);
    const int8_t * const Xq_t = Xq + (int64_t) t * K;
    const float  * const Xs_t = Xs + (int64_t) t * nk_s;

    auto load_xeff = [&](int idx) -> double {
        const int u     = idx >> 7;
        const int in_u  = idx & 127;
        const int q     = in_u >> 2;
        const int bq    = in_u & 3;
        const int pq    = ((q & 3) << 3) | (q >> 2);
        const uint32_t w = reinterpret_cast<const uint32_t *>(Xq_t + (int64_t) u * 128)[pq];
        const int8_t qv = (int8_t) ((w >> (8 * bq)) & 0xFFu);
        const float  dx = __ldg(Xs_t + (is_s256 ? (u >> 1) : u));
        return (double) qv * (double) dx;
    };

    double x2 = 0.0;
    double z_acc[HC_MAX_R];
#pragma unroll
    for (int r = 0; r < HC_MAX_R; ++r) z_acc[r] = 0.0;

    for (int idx = tid; idx < K; idx += 512) {
        const double xv = load_xeff(idx);
        x2 += xv * xv;
        for (int r = 0; r < R; ++r) {
            z_acc[r] += xv * (double) __ldg(Q_rot + (int64_t) r * K + idx);
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        x2 += __shfl_xor_sync(0xffffffffu, x2, off);
        for (int r = 0; r < R; ++r) {
            z_acc[r] += __shfl_xor_sync(0xffffffffu, z_acc[r], off);
        }
    }

    __shared__ double s_dred[16];
    __shared__ double s_z[HC_MAX_R];
    if (lane == 0) s_dred[warp] = x2;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int w = 0; w < 16; ++w) tot += s_dred[w];
        out_stats->x_eff_norm[t] = isfinite(tot) ? __double2float_ru(sqrt(tot) * (1.0 + 1e-6)) : INFINITY;
    }

    if (R == 0) {
        if (tid == 0) {
            out_stats->z_norm[t]       = 0.0f;
            out_stats->x_perp_norm[t]  = out_stats->x_eff_norm[t];
            out_stats->qx_perp_norm[t] = 0.0f;
        }
        return;
    }
    __syncthreads();

    for (int r = 0; r < R; ++r) {
        if (lane == 0) s_dred[warp] = z_acc[r];
        __syncthreads();
        if (tid == 0) {
            double tot = 0.0;
            for (int w = 0; w < 16; ++w) tot += s_dred[w];
            s_z[r] = tot;
            out_stats->z[t * HC_MAX_R + r] = (float) tot;
        }
        __syncthreads();
    }

    double xp2 = 0.0;
    double qxp_acc[HC_MAX_R];
#pragma unroll
    for (int r = 0; r < HC_MAX_R; ++r) qxp_acc[r] = 0.0;

    for (int idx = tid; idx < K; idx += 512) {
        double xp = load_xeff(idx);
        for (int r = 0; r < R; ++r) {
            xp -= s_z[r] * (double) __ldg(Q_rot + (int64_t) r * K + idx);
        }
        xp2 += xp * xp;
        for (int r = 0; r < R; ++r) {
            qxp_acc[r] += xp * (double) __ldg(Q_rot + (int64_t) r * K + idx);
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        xp2 += __shfl_xor_sync(0xffffffffu, xp2, off);
        for (int r = 0; r < R; ++r) {
            qxp_acc[r] += __shfl_xor_sync(0xffffffffu, qxp_acc[r], off);
        }
    }
    if (lane == 0) s_dred[warp] = xp2;
    __syncthreads();
    if (tid == 0) {
        double tot_xp = 0.0;
        double tot_z2 = 0.0;
        for (int w = 0; w < 16; ++w) tot_xp += s_dred[w];
        for (int r = 0; r < R; ++r) tot_z2 += s_z[r] * s_z[r];
        out_stats->x_perp_norm[t] = isfinite(tot_xp) ? __double2float_ru(sqrt(tot_xp) * (1.0 + 1e-6)) : INFINITY;
        out_stats->z_norm[t]      = isfinite(tot_z2) ? __double2float_ru(sqrt(tot_z2) * (1.0 + 1e-6)) : INFINITY;
    }
    __syncthreads();

    double qxp2 = 0.0;
    for (int r = 0; r < R; ++r) {
        if (lane == 0) s_dred[warp] = qxp_acc[r];
        __syncthreads();
        if (tid == 0) {
            double tot = 0.0;
            for (int w = 0; w < 16; ++w) tot += s_dred[w];
            qxp2 += tot * tot;
        }
        __syncthreads();
    }
    if (tid == 0) {
        double ze2 = 0.0;
        for (int r = 0; r < R; ++r) {
            const double dz = s_z[r] - (double) (float) s_z[r];
            ze2 += dz * dz;
        }
        out_stats->qx_perp_norm[t] = (isfinite(qxp2) && isfinite(ze2))
            ? __double2float_ru((sqrt(qxp2) + sqrt(ze2)) * (1.0 + 1e-6))
            : INFINITY;
    }
}

// =================================================================================================
// Stage 1.5b: Screen all cold slabs (16 threads / half-warp per slab).
//   - Pruned slabs write (-inf in top-K mode, ub in mass mode) directly to dst.
//   - Active slabs append slab index to active_slabs via atomicAdd(d_cnt, 1).
// =================================================================================================
template <int T, int R>
static __global__ void __launch_bounds__(256) k_hc_screen_cold(
        const hc_x_stats * __restrict__ stats,
        const int32_t    * __restrict__ cold_tok,
        const void       * __restrict__ cold_alpha,
        const float      * __restrict__ cold_alnorm,
        const float      * __restrict__ cold_delta,
        const float      * __restrict__ cold_rho,
        const float      * __restrict__ cold_fma,
        float            * __restrict__ dst,
        int64_t                         sd,
        int                             n_cold_slabs,
        int                             top_k,
        int32_t          * __restrict__ active_slabs,
        int32_t          * __restrict__ d_cnt) {
    const int tid  = (int) threadIdx.x;
    const int hw   = tid >> 4;
    const int r    = tid & 15;
    const int slab = (int) blockIdx.x * 16 + hw;
    const bool valid = (slab < n_cold_slabs);

    bool row_need = false;
    float ub[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        ub[t] = INFINITY;
    }

    if (valid) {
        const int row_i = slab * 16 + r;
        const float rho = __ldg(cold_rho + row_i);
        const float fma = __ldg(cold_fma + row_i);
        const float aln = (R > 0) ? __ldg(cold_alnorm + row_i) : 0.0f;
        const float del = (R > 1) ? __ldg(cold_delta  + row_i) : 0.0f;

        if constexpr (R == 0) {
            const float eff_r = __fadd_ru(rho, fma);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                ub[t] = __fmul_ru(eff_r, stats->x_eff_norm[t]);
                if (!(ub[t] < stats->tau[t])) {
                    row_need = true;
                }
            }
        } else if constexpr (R == 1) {
            const float a0 = __ldg(reinterpret_cast<const float *>(cold_alpha) + row_i);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float u = __fmaf_ru(a0, stats->z[t * HC_MAX_R + 0], __fmul_ru(rho, stats->x_perp_norm[t]));
                u = __fmaf_ru(aln, stats->qx_perp_norm[t], u);
                u = __fmaf_ru(fma, stats->x_eff_norm[t], u);
                ub[t] = u;
                if (!(u < stats->tau[t])) {
                    row_need = true;
                }
            }
        } else {
            const uint16_t * const a_ptr = reinterpret_cast<const uint16_t *>(cold_alpha) + (int64_t) row_i * R;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float u = 0.0f;
                for (int q = 0; q < R; ++q) {
                    const float aq = __half2float(__ushort_as_half(__ldg(a_ptr + q)));
                    u = __fmaf_ru(aq, stats->z[t * HC_MAX_R + q], u);
                }
                u = __fmaf_ru(del, stats->z_norm[t], u);
                u = __fmaf_ru(rho, stats->x_perp_norm[t], u);
                u = __fmaf_ru(aln, stats->qx_perp_norm[t], u);
                u = __fmaf_ru(fma, stats->x_eff_norm[t], u);
                ub[t] = u;
                if (!(u < stats->tau[t])) {
                    row_need = true;
                }
            }
        }
    }

    // All 32 lanes participate in ballot_sync to avoid warp-divergence UB
    const uint32_t mask_all = __ballot_sync(0xffffffffu, row_need);
    const uint32_t hw_mask  = (hw & 1) ? (mask_all >> 16) : (mask_all & 0xFFFFu);
    const bool slab_need    = (hw_mask != 0u);

    if (valid) {
        if (!slab_need) {
            const int32_t tok = cold_tok[slab * 16 + r];
#pragma unroll
            for (int t = 0; t < T; ++t) {
                dst[(int64_t) t * sd + tok] = (top_k > 0) ? -INFINITY : ub[t];
            }
        } else if (r == 0) {
            const int pos = atomicAdd(d_cnt, 1);
            active_slabs[pos] = slab;
        }
    }
}

// =================================================================================================
// Stage 2 (Mode 1, T = 1): Persistent AI65NL dp4a worker over active_slabs
// =================================================================================================
template <int WARPS, bool S256, bool USE_ACTIVE = true>
static __global__ void __launch_bounds__(WARPS * 32, (WARPS == 8) ? 4 : ((WARPS == 3) ? 10 : 8))
k_hc_ai65_cold_t1(
        const uint8_t * __restrict__ W_cold,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        const int32_t * __restrict__ cold_tok,
        float         * __restrict__ Y,
        const int32_t * __restrict__ active_slabs,
        const int32_t * __restrict__ d_cnt,
        int                          n_slabs,
        int                          K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ int s_n_active;
    if constexpr (USE_ACTIVE) {
        if (threadIdx.x == 0) {
            s_n_active = *d_cnt;
        }
        __syncthreads();
        if ((int) blockIdx.x >= s_n_active) {
            return;
        }
    } else {
        if (threadIdx.x == 0) {
            s_n_active = n_slabs;
        }
        __syncthreads();
    }

    extern __shared__ __align__(16) uint8_t smem[];
    uint16_t * const s_lut_u16 = reinterpret_cast<uint16_t *>(smem);
    float    * const s_red     = reinterpret_cast<float *>(smem + HC_AI65_LUT_B);

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = lane >> 4;
    const int m    = lane & 15;

    for (int i = tid; i < 256; i += WARPS * 32) {
        reinterpret_cast<uint4 *>(s_lut_u16)[i] = reinterpret_cast<const uint4 *>(d_hc_pair_lut_u16)[i];
    }
    __syncthreads();

    const int nk = K >> 7;
    const int64_t slab_bytes = (int64_t) nk * HC_AI65_UNIT_B;
    const uint64_t pol = hc_l2_evict_first();

    for (int idx = (int) blockIdx.x; idx < s_n_active; idx += (int) gridDim.x) {
        const int slab = USE_ACTIVE ? active_slabs[idx] : idx;
        const uint8_t * const W_slab = W_cold + (int64_t) slab * slab_bytes;

        float total = 0.0f;
        for (int u = warp; u < nk; u += WARPS) {
            uint32_t xq[16];
            hc_load_xq_perm64(Xq + (int64_t) u * 128, h, xq);
            const float dx = __ldg(Xs + (S256 ? (u >> 1) : u));
            total += hc_unit_dot_dp4a_ef(W_slab + (int64_t) u * HC_AI65_UNIT_B, s_lut_u16, xq, dx, h, m, u & 1, pol);
        }

        total += __shfl_xor_sync(0xffffffffu, total, 16);
        if (h == 0) {
            s_red[warp * 16 + m] = total;
        }
        __syncthreads();

        if (warp == 0 && lane < 16) {
            float sum = s_red[lane];
#pragma unroll
            for (int w = 1; w < WARPS; ++w) {
                sum += s_red[w * 16 + lane];
            }
            const int out_idx = cold_tok ? cold_tok[slab * 16 + lane] : (slab * 16 + lane);
            Y[out_idx] = sum;
        }
        __syncthreads();
    }
#else
    (void) W_cold; (void) Xq; (void) Xs; (void) cold_tok; (void) Y; (void) active_slabs; (void) d_cnt; (void) n_slabs; (void) K;
#endif
}

// =================================================================================================
// Stage 2 (Mode 1, T = 2..8): Persistent AI65NL IMMA.16832.S8 worker over active_slabs
// =================================================================================================
template <int WARPS, bool S256>
static __global__ void __launch_bounds__(WARPS * 32, (WARPS == 3) ? 4 : 3)
k_hc_ai65_cold_imma(
        const uint8_t * __restrict__ W_cold,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        const int32_t * __restrict__ cold_tok,
        float         * __restrict__ Y,
        int64_t                      sd,
        const int32_t * __restrict__ active_slabs,
        const int32_t * __restrict__ d_cnt,
        int                          N,
        int                          K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ int s_n_active;
    if (threadIdx.x == 0) {
        s_n_active = *d_cnt;
    }
    __syncthreads();
    if ((int) blockIdx.x >= s_n_active) {
        return;
    }

    extern __shared__ __align__(16) uint8_t smem[];
    uint16_t * const s_lut     = reinterpret_cast<uint16_t *>(smem);
    uint8_t  * const ring_base = smem + HC_AI65_LUT_B;

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    for (int i = tid; i < 256; i += WARPS * 32) {
        reinterpret_cast<uint4 *>(s_lut)[i] = reinterpret_cast<const uint4 *>(d_hc_pair_lut_u16)[i];
    }
    __syncthreads();

    const int nk   = K >> 7;
    const int nk_s = S256 ? (K >> 8) : nk;
    const bool has_n = (g < N);
    const int8_t * xr = Xq + (has_n ? (int64_t) g : 0) * K + t * 32;
    const int c0      = 2 * t;
    const int c1      = c0 + 1;
    const float * xs0 = (c0 < N) ? (Xs + (int64_t) c0 * nk_s) : nullptr;
    const float * xs1 = (c1 < N) ? (Xs + (int64_t) c1 * nk_s) : nullptr;

    const hc_JOffs jo0 = hc_make_j_offs(0, g, t);
    const hc_JOffs jo1 = hc_make_j_offs(1, g, t);
    uint8_t * const warp_ring = ring_base + warp * (2 * HC_AI65_UNIT_B);
    constexpr int MAGIC_I2F = 0x4B400000;
    constexpr float MAGIC_SUB = 12582912.0f;

    for (int idx = (int) blockIdx.x; idx < s_n_active; idx += (int) gridDim.x) {
        const int slab = active_slabs[idx];
        const uint8_t * const W_slab = W_cold + (int64_t) slab * nk * HC_AI65_UNIT_B;

        auto load_unit = [&](int u, int stage) {
            const uint64_t pol = hc_l2_evict_first();
            uint8_t       * dst = warp_ring + stage * HC_AI65_UNIT_B;
            const uint8_t * src = W_slab + (int64_t) u * HC_AI65_UNIT_B;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int kidx = i * 32 + lane;
                if (kidx < 106) {
                    hc_cp_async16_ef(dst + kidx * 16, src + kidx * 16, pol);
                }
            }
            hc_cp_async_commit();
        };

        auto ldx_u = [&](int u, uint4 & v0, uint4 & v1) {
            if (has_n && u < nk) {
                const uint4 * src = reinterpret_cast<const uint4 *>(xr + (int64_t) u * 128);
                v0 = __ldg(src);
                v1 = __ldg(src + 1);
            } else {
                v0 = make_uint4(0u, 0u, 0u, 0u);
                v1 = make_uint4(0u, 0u, 0u, 0u);
            }
        };

        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        const int u0 = warp;
        if (u0 < nk) {
            load_unit(u0, 0);
        }
        uint4 nx0, nx1;
        ldx_u(u0, nx0, nx1);

        int stage = 0;
        for (int u = u0; u < nk; u += WARPS) {
            const int u_next = u + WARPS;
            if (u_next < nk) {
                load_unit(u_next, stage ^ 1);
                hc_cp_async_wait<1>();
            } else {
                hc_cp_async_wait<0>();
            }
            __syncwarp();

            const uint8_t  * unit_s = warp_ring + stage * HC_AI65_UNIT_B;
            const int        u_odd  = u & 1;
            const half     * sd_w   = reinterpret_cast<const half *>(unit_s + (u_odd ? 0 : 1664));
            const uint32_t * sw_h0  = reinterpret_cast<const uint32_t *>(unit_s + (u_odd ? 32 : 0));
            const uint32_t * sw_h1  = sw_h0 + 13 * 16;

            const float d0 = __half2float(sd_w[g]);
            const float d1 = __half2float(sd_w[g + 8]);

            const uint4 x0 = nx0;
            const uint4 x1 = nx1;
            ldx_u(u_next, nx0, nx1);

            int p[4];
            uint32_t a[4];
            hc_decode_a_frag_smem(sw_h0, s_lut, jo0, a);
            hc_mma_s8_magic(p, a, x0.x, x0.y, MAGIC_I2F);
            hc_decode_a_frag_smem(sw_h0, s_lut, jo1, a);
            hc_mma_s8_acc(p, a, x0.z, x0.w);
            hc_decode_a_frag_smem(sw_h1, s_lut, jo0, a);
            hc_mma_s8_acc(p, a, x1.x, x1.y);
            hc_decode_a_frag_smem(sw_h1, s_lut, jo1, a);
            hc_mma_s8_acc(p, a, x1.z, x1.w);

            const int us = S256 ? (u >> 1) : u;
            const float dx0 = xs0 ? __ldg(xs0 + us) : 0.0f;
            const float dx1 = xs1 ? __ldg(xs1 + us) : 0.0f;
            acc[0] = __fmaf_rn(__int_as_float(p[0]) - MAGIC_SUB, d0 * dx0, acc[0]);
            acc[1] = __fmaf_rn(__int_as_float(p[1]) - MAGIC_SUB, d0 * dx1, acc[1]);
            acc[2] = __fmaf_rn(__int_as_float(p[2]) - MAGIC_SUB, d1 * dx0, acc[2]);
            acc[3] = __fmaf_rn(__int_as_float(p[3]) - MAGIC_SUB, d1 * dx1, acc[3]);

            stage ^= 1;
        }

        hc_cp_async_wait<0>();
        __syncthreads();

        float * const red = reinterpret_cast<float *>(ring_base);
        if (warp > 0) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                red[((warp - 1) * 4 + k) * 32 + lane] = acc[k];
            }
        }
        __syncthreads();

        if (warp == 0) {
#pragma unroll
            for (int w = 0; w < WARPS - 1; ++w) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    acc[k] += red[(w * 4 + k) * 32 + lane];
                }
            }
            const int32_t t0 = cold_tok[slab * 16 + g];
            const int32_t t1 = cold_tok[slab * 16 + g + 8];
            if (c0 < N) {
                Y[(int64_t) c0 * sd + t0] = acc[0];
                Y[(int64_t) c0 * sd + t1] = acc[2];
            }
            if (c1 < N) {
                Y[(int64_t) c1 * sd + t0] = acc[1];
                Y[(int64_t) c1 * sd + t1] = acc[3];
            }
        }
        __syncthreads(); // Ensure warp 0 finishes reading red before next slab overwrites ring_base
    }
#else
    (void) W_cold; (void) Xq; (void) Xs; (void) cold_tok; (void) Y; (void) sd;
    (void) active_slabs; (void) d_cnt; (void) N; (void) K;
#endif
}

// =================================================================================================
// Stage 2 (Mode 2, T = 1..8): Persistent OUTCOLD 2-bit dp4a worker (2.125 bpw)
//   Reuses Xq & Xs from ai_prep_cache! When active_slabs == nullptr, scores all n_cold_slabs (T > 8 chunks).
// =================================================================================================
template <int WARPS, int T, bool S256, bool USE_ACTIVE_LIST>
static __global__ void __launch_bounds__(WARPS * 32)
k_hc_outcold_worker(
        const uint8_t * __restrict__ W_outcold,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        const int32_t * __restrict__ cold_tok,
        float         * __restrict__ Y,
        int64_t                      sd,
        const int32_t * __restrict__ active_slabs,
        const int32_t * __restrict__ d_cnt,
        int                          n_cold_slabs,
        int                          K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ int s_n_active;
    if constexpr (USE_ACTIVE_LIST) {
        if (threadIdx.x == 0) {
            s_n_active = *d_cnt;
        }
        __syncthreads();
        if ((int) blockIdx.x >= s_n_active) {
            return;
        }
    } else {
        if (threadIdx.x == 0) {
            s_n_active = n_cold_slabs;
        }
        __syncthreads();
    }

    extern __shared__ __align__(16) uint8_t smem[];
    uint32_t * const s_q2_lut = reinterpret_cast<uint32_t *>(smem);                          // 1024 B
    uint32_t * const s_xq     = reinterpret_cast<uint32_t *>(smem + 1024);                   // WARPS * T * 32 * 4 B
    float    * const s_dx     = reinterpret_cast<float *>(s_xq + WARPS * T * 32);            // WARPS * T * 4 B
    float    * const s_red    = s_dx + WARPS * T;                                            // WARPS * T * 16 * 4 B

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h    = lane >> 4;
    const int m    = lane & 15;

    for (int i = tid; i < 256; i += WARPS * 32) {
        s_q2_lut[i] = d_outcold_q2_lut[i];
    }
    __syncthreads();

    const int nk   = K >> 7;
    const int nk_s = S256 ? (K >> 8) : nk;
    const int64_t slab_bytes = (int64_t) nk * HC_OUTCOLD_UNIT;
    const uint64_t pol = hc_l2_evict_first();

    uint32_t * const s_xq_w = s_xq + warp * T * 32;
    float    * const s_dx_w = s_dx + warp * T;
    const int perm_q = ((lane & 3) << 3) | (lane >> 2);

    for (int idx = (int) blockIdx.x; idx < s_n_active; idx += (int) gridDim.x) {
        const int slab = USE_ACTIVE_LIST ? active_slabs[idx] : idx;
        const uint8_t * const W_slab = W_outcold + (int64_t) slab * slab_bytes;

        float total[T];
#pragma unroll
        for (int t = 0; t < T; ++t) total[t] = 0.0f;

        for (int u = warp; u < nk; u += WARPS) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const uint32_t * const xq_u = reinterpret_cast<const uint32_t *>(Xq + (int64_t) t * K + (int64_t) u * 128);
                s_xq_w[t * 32 + lane] = __ldg(xq_u + perm_q);
            }
            if (lane < T) {
                s_dx_w[lane] = __ldg(Xs + (int64_t) lane * nk_s + (S256 ? (u >> 1) : u));
            }
            __syncwarp();

            const uint8_t  * const unit = W_slab + (int64_t) u * HC_OUTCOLD_UNIT;
            const float            d_w  = __half2float(__ushort_as_half(hc_ld_na_ef_u16(reinterpret_cast<const uint16_t *>(unit) + m, pol)));
            const uint32_t * const wptr = reinterpret_cast<const uint32_t *>(unit + 32) + h * (4 * 16) + m;

            int acc_i[T];
#pragma unroll
            for (int t = 0; t < T; ++t) acc_i[t] = 0;

#pragma unroll
            for (int wi = 0; wi < 4; ++wi) {
                const uint32_t w = hc_ld_na_ef_u32(wptr + wi * 16, pol);
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t w_s8x4 = s_q2_lut[(w >> (8 * b)) & 0xFFu];
                    const int q_idx = h * 16 + wi * 4 + b;
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        acc_i[t] = __dp4a((int) w_s8x4, (int) s_xq_w[t * 32 + q_idx], acc_i[t]);
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                total[t] += __int2float_rn(acc_i[t]) * (d_w * s_dx_w[t]);
            }
            __syncwarp();
        }

#pragma unroll
        for (int t = 0; t < T; ++t) {
            total[t] += __shfl_xor_sync(0xffffffffu, total[t], 16);
        }
        if (h == 0) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                s_red[(warp * T + t) * 16 + m] = total[t];
            }
        }
        __syncthreads();

        for (int kidx = tid; kidx < T * 16; kidx += WARPS * 32) {
            const int t_idx = kidx >> 4;
            const int row   = kidx & 15;
            float sum = s_red[t_idx * 16 + row];
#pragma unroll
            for (int w = 1; w < WARPS; ++w) {
                sum += s_red[(w * T + t_idx) * 16 + row];
            }
            const int32_t tok = cold_tok[slab * 16 + row];
            Y[(int64_t) t_idx * sd + tok] = sum;
        }
        __syncthreads();
    }
#else
    (void) W_outcold; (void) Xq; (void) Xs; (void) cold_tok; (void) Y; (void) sd;
    (void) active_slabs; (void) d_cnt; (void) n_cold_slabs; (void) K;
#endif
}

// =================================================================================================
// Utility Scatter & Telemetry Kernels
// =================================================================================================
static __global__ void k_hc_scatter_rows(
        const float   * __restrict__ src_perm,
        const int32_t * __restrict__ perm_to_tok,
        float         * __restrict__ dst,
        int64_t                      sd,
        int                          M,
        int                          T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) M * T) {
        return;
    }
    const int t = (int) (i / M);
    const int r = (int) (i - (int64_t) t * M);
    dst[(int64_t) t * sd + perm_to_tok[r]] = src_perm[i];
}

static __global__ void k_hc_count(
        const int32_t * __restrict__ d_cnt,
        int                          fixed_kept,
        int                          T,
        int                          n_cold_slabs,
        hc_counters   *              c) {
    const unsigned long long kept = (unsigned long long) (d_cnt ? *d_cnt : fixed_kept);
    atomicAdd(&c->calls, 1ull);
    atomicAdd(&c->cols, (unsigned long long) T);
    atomicAdd(&c->cold_slabs_total, (unsigned long long) n_cold_slabs);
    atomicAdd(&c->cold_slabs_kept, kept);
    if (kept == 0ull) {
        atomicAdd(&c->lazy_exit_calls, 1ull);
    }
}

template <int T>
static void launch_screen_cold_t(
        int R,
        const hc_x_stats * stats,
        const hc_entry   & e,
        float            * dst,
        int64_t            sd,
        int32_t          * active_slabs,
        int32_t          * d_cnt,
        cudaStream_t       stream) {
    const int grid = (e.n_cold_slabs + 15) / 16;
    if (R == 0) {
        k_hc_screen_cold<T, 0><<<grid, 256, 0, stream>>>(
            stats, e.d_cold_tok, e.d_cold_alpha, e.d_cold_alnorm, e.d_cold_delta, e.d_cold_rho, e.d_cold_fma,
            dst, sd, e.n_cold_slabs, e.top_k, active_slabs, d_cnt);
    } else if (R == 1) {
        k_hc_screen_cold<T, 1><<<grid, 256, 0, stream>>>(
            stats, e.d_cold_tok, e.d_cold_alpha, e.d_cold_alnorm, e.d_cold_delta, e.d_cold_rho, e.d_cold_fma,
            dst, sd, e.n_cold_slabs, e.top_k, active_slabs, d_cnt);
    } else {
        // Compile-time dispatch for R <= 16 (uses exact e.R inside or R=16)
        k_hc_screen_cold<T, 16><<<grid, 256, 0, stream>>>(
            stats, e.d_cold_tok, e.d_cold_alpha, e.d_cold_alnorm, e.d_cold_delta, e.d_cold_rho, e.d_cold_fma,
            dst, sd, e.n_cold_slabs, e.top_k, active_slabs, d_cnt);
    }
}

template <int T, bool S256, bool USE_ACTIVE>
static void launch_outcold_impl(
        const uint8_t * W_outcold, const int8_t * Xq, const float * Xs,
        const int32_t * cold_tok, float * Y, int64_t sd,
        const int32_t * active_slabs, const int32_t * d_cnt,
        int n_cold_slabs, int K, int grid, cudaStream_t stream) {
    const int nk = K >> 7;
    const bool use3 = ((nk % 4) != 0 && (nk % 3) == 0);
    if (use3) {
        constexpr int smem = 1024 + 3 * T * 32 * 4 + 3 * T * 4 + 3 * T * 16 * 4;
        k_hc_outcold_worker<3, T, S256, USE_ACTIVE><<<grid, 3 * 32, smem, stream>>>(
            W_outcold, Xq, Xs, cold_tok, Y, sd, active_slabs, d_cnt, n_cold_slabs, K);
    } else {
        constexpr int smem = 1024 + 4 * T * 32 * 4 + 4 * T * 4 + 4 * T * 16 * 4;
        k_hc_outcold_worker<4, T, S256, USE_ACTIVE><<<grid, 4 * 32, smem, stream>>>(
            W_outcold, Xq, Xs, cold_tok, Y, sd, active_slabs, d_cnt, n_cold_slabs, K);
    }
}

template <bool S256, bool USE_ACTIVE>
static void launch_outcold_t(
        const uint8_t * W_outcold, const int8_t * Xq, const float * Xs,
        const int32_t * cold_tok, float * Y, int64_t sd,
        const int32_t * active_slabs, const int32_t * d_cnt,
        int n_cold_slabs, int T, int K, int grid, cudaStream_t stream) {
    switch (T) {
        case 1: launch_outcold_impl<1, S256, USE_ACTIVE>(W_outcold, Xq, Xs, cold_tok, Y, sd, active_slabs, d_cnt, n_cold_slabs, K, grid, stream); break;
        case 2: launch_outcold_impl<2, S256, USE_ACTIVE>(W_outcold, Xq, Xs, cold_tok, Y, sd, active_slabs, d_cnt, n_cold_slabs, K, grid, stream); break;
        case 3: launch_outcold_impl<3, S256, USE_ACTIVE>(W_outcold, Xq, Xs, cold_tok, Y, sd, active_slabs, d_cnt, n_cold_slabs, K, grid, stream); break;
        case 4: launch_outcold_impl<4, S256, USE_ACTIVE>(W_outcold, Xq, Xs, cold_tok, Y, sd, active_slabs, d_cnt, n_cold_slabs, K, grid, stream); break;
        case 5: launch_outcold_impl<5, S256, USE_ACTIVE>(W_outcold, Xq, Xs, cold_tok, Y, sd, active_slabs, d_cnt, n_cold_slabs, K, grid, stream); break;
        case 6: launch_outcold_impl<6, S256, USE_ACTIVE>(W_outcold, Xq, Xs, cold_tok, Y, sd, active_slabs, d_cnt, n_cold_slabs, K, grid, stream); break;
        case 7: launch_outcold_impl<7, S256, USE_ACTIVE>(W_outcold, Xq, Xs, cold_tok, Y, sd, active_slabs, d_cnt, n_cold_slabs, K, grid, stream); break;
        case 8: launch_outcold_impl<8, S256, USE_ACTIVE>(W_outcold, Xq, Xs, cold_tok, Y, sd, active_slabs, d_cnt, n_cold_slabs, K, grid, stream); break;
        default: GGML_ABORT("hotcold_head: invalid T for OUTCOLD");
    }
}

static void launch_ai65_cold(
        const uint8_t * W_cold, const int8_t * Xq, const float * Xs,
        const int32_t * cold_tok, float * Y, int64_t sd,
        const int32_t * active_slabs, const int32_t * d_cnt,
        int n_cold_slabs, int T, int K, bool is_s256, int nsm, cudaStream_t stream) {
    const int nk   = K >> 7;
    const bool use3 = ((nk % 4) != 0 && (nk % 3) == 0);
    const int grid = std::max(1, std::min(n_cold_slabs, 8 * nsm));

    if (T == 1) {
        if (use3) {
            constexpr int smem = HC_AI65_LUT_B + 3 * 16 * (int) sizeof(float);
            if (is_s256) k_hc_ai65_cold_t1<3, true,  true><<<grid, 3 * 32, smem, stream>>>(W_cold, Xq, Xs, cold_tok, Y, active_slabs, d_cnt, n_cold_slabs, K);
            else         k_hc_ai65_cold_t1<3, false, true><<<grid, 3 * 32, smem, stream>>>(W_cold, Xq, Xs, cold_tok, Y, active_slabs, d_cnt, n_cold_slabs, K);
        } else {
            constexpr int smem = HC_AI65_LUT_B + 4 * 16 * (int) sizeof(float);
            if (is_s256) k_hc_ai65_cold_t1<4, true,  true><<<grid, 4 * 32, smem, stream>>>(W_cold, Xq, Xs, cold_tok, Y, active_slabs, d_cnt, n_cold_slabs, K);
            else         k_hc_ai65_cold_t1<4, false, true><<<grid, 4 * 32, smem, stream>>>(W_cold, Xq, Xs, cold_tok, Y, active_slabs, d_cnt, n_cold_slabs, K);
        }
        return;
    }

    if (use3) {
        constexpr int smem = HC_AI65_LUT_B + 3 * 2 * HC_AI65_UNIT_B;
        (void) cudaFuncSetAttribute(
            is_s256 ? reinterpret_cast<const void *>(k_hc_ai65_cold_imma<3, true >)
                    : reinterpret_cast<const void *>(k_hc_ai65_cold_imma<3, false>),
            cudaFuncAttributePreferredSharedMemoryCarveout, 50);
        if (is_s256) k_hc_ai65_cold_imma<3, true ><<<grid, 3 * 32, smem, stream>>>(W_cold, Xq, Xs, cold_tok, Y, sd, active_slabs, d_cnt, T, K);
        else         k_hc_ai65_cold_imma<3, false><<<grid, 3 * 32, smem, stream>>>(W_cold, Xq, Xs, cold_tok, Y, sd, active_slabs, d_cnt, T, K);
    } else {
        constexpr int smem = HC_AI65_LUT_B + 4 * 2 * HC_AI65_UNIT_B;
        (void) cudaFuncSetAttribute(
            is_s256 ? reinterpret_cast<const void *>(k_hc_ai65_cold_imma<4, true >)
                    : reinterpret_cast<const void *>(k_hc_ai65_cold_imma<4, false>),
            cudaFuncAttributePreferredSharedMemoryCarveout, 50);
        if (is_s256) k_hc_ai65_cold_imma<4, true ><<<grid, 4 * 32, smem, stream>>>(W_cold, Xq, Xs, cold_tok, Y, sd, active_slabs, d_cnt, T, K);
        else         k_hc_ai65_cold_imma<4, false><<<grid, 4 * 32, smem, stream>>>(W_cold, Xq, Xs, cold_tok, Y, sd, active_slabs, d_cnt, T, K);
    }
}

static void hc_forward_full(
        ggml_backend_cuda_context & ctx,
        const hc_entry            * e,
        const ggml_tensor         * src0,
        const ggml_tensor         * src1,
        float                     * dst_ptr,
        int64_t                     sd,
        int64_t                     T64,
        cudaStream_t                stream) {
    if (e->mode == 1) {
        ggml_cuda_pool_alloc<float> y_perm(ctx.pool(), (size_t) e->M * (size_t) T64);
        ggml_tensor w_all = *src0;
        w_all.data      = const_cast<uint8_t *>(e->w_hot);
        w_all.view_src  = nullptr;
        w_all.view_offs = 0;
        ggml_tensor y_dst = {};
        y_dst.type  = GGML_TYPE_F32;
        y_dst.ne[0] = e->M; y_dst.ne[1] = src1->ne[1]; y_dst.ne[2] = src1->ne[2]; y_dst.ne[3] = src1->ne[3];
        y_dst.nb[0] = sizeof(float);
        y_dst.nb[1] = (size_t) e->M * sizeof(float);
        y_dst.nb[2] = y_dst.nb[1] * (size_t) y_dst.ne[1];
        y_dst.nb[3] = y_dst.nb[2] * (size_t) y_dst.ne[2];
        y_dst.data  = y_perm.get();
        ggml_cuda_mul_mat_ai65nl(ctx, &w_all, src1, &y_dst);

        const int64_t total = e->M * T64;
        const int blocks = (int) ((total + 255) / 256);
        k_hc_scatter_rows<<<blocks, 256, 0, stream>>>(
            y_perm.get(), e->d_perm_to_tok, dst_ptr, sd, (int) e->M, (int) T64);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // Mode 2 (OUTCOLD): score hot in AI65NL (scatter), then OUTCOLD chunks of 8 columns
    ggml_cuda_pool_alloc<float> y_hot(ctx.pool(), (size_t) e->N_hot * (size_t) T64);
    ggml_tensor w_hot = *src0;
    w_hot.ne[1]    = e->N_hot;
    w_hot.nb[2]    = w_hot.nb[1] * (size_t) e->N_hot;
    w_hot.nb[3]    = w_hot.nb[2];
    w_hot.data     = const_cast<uint8_t *>(e->w_hot);
    w_hot.view_src = nullptr;
    w_hot.view_offs = 0;
    ggml_tensor y_hd = {};
    y_hd.type  = GGML_TYPE_F32;
    y_hd.ne[0] = e->N_hot; y_hd.ne[1] = src1->ne[1]; y_hd.ne[2] = src1->ne[2]; y_hd.ne[3] = src1->ne[3];
    y_hd.nb[0] = sizeof(float); y_hd.nb[1] = (size_t) e->N_hot * sizeof(float);
    y_hd.nb[2] = y_hd.nb[1] * (size_t) y_hd.ne[1]; y_hd.nb[3] = y_hd.nb[2] * (size_t) y_hd.ne[2];
    y_hd.data  = y_hot.get();
    ggml_cuda_mul_mat_ai65nl(ctx, &w_hot, src1, &y_hd);

    const int64_t total_h = e->N_hot * T64;
    k_hc_scatter_rows<<<(int) ((total_h + 255) / 256), 256, 0, stream>>>(
        y_hot.get(), e->d_hot_tok, dst_ptr, sd, (int) e->N_hot, (int) T64);

    ensure_outcold_lut(ctx.device);
    for (int64_t t0 = 0; t0 < T64; t0 += HC_MAX_T) {
        const int nt = (int) std::min<int64_t>(HC_MAX_T, T64 - t0);
        ggml_cuda_pool_alloc<int8_t> qa(ctx.pool());
        ggml_cuda_pool_alloc<float>  sa(ctx.pool());
        int8_t * q_ptr = nullptr;
        float  * s_ptr = nullptr;
        bool is_s256 = false;
        ggml_cuda_ai65nl_verify_prep_s128(
            ctx, nullptr, reinterpret_cast<const float *>(src1->data) + t0 * e->K,
            nt, (int) e->K, qa, sa, q_ptr, s_ptr, is_s256);
        if (is_s256) {
            launch_outcold_t<true, false>(
                e->w_cold, q_ptr, s_ptr, e->d_cold_tok, dst_ptr + t0 * sd, sd,
                nullptr, nullptr, e->n_cold_slabs, nt, (int) e->K, e->n_cold_slabs, stream);
        } else {
            launch_outcold_t<false, false>(
                e->w_cold, q_ptr, s_ptr, e->d_cold_tok, dst_ptr + t0 * sd, sd,
                nullptr, nullptr, e->n_cold_slabs, nt, (int) e->K, e->n_cold_slabs, stream);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

bool ggml_cuda_hotcold_head_forward(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (g_ggml_cuda_outcold_on && ggml_cuda_outcold_forward(ctx, dst)) {
        return true;
    }
    const hc_entry * e = dst->op == GGML_OP_MUL_MAT ? hc_find(dst->src[0]) : nullptr;
    if (e == nullptr) {
        if (hc_touches(dst)) {
            GGML_ABORT("hotcold_head: %s (%s) reads the split hot/cold output head; only MUL_MAT is supported",
                       dst->name, ggml_op_name(dst->op));
        }
        return false;
    }

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    if (ctx.device != e->device || src0->view_src != nullptr || src1->type != GGML_TYPE_F32 ||
            dst->type != GGML_TYPE_F32 || src0->ne[0] != e->K || src0->ne[1] != e->M ||
            src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[0] != e->K || src1->nb[0] != sizeof(float) ||
            !ggml_is_contiguous(src1) || dst->ne[0] != e->M || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            dst->nb[0] != sizeof(float) || (dst->nb[1] % sizeof(float)) != 0) {
        GGML_ABORT("hotcold_head: unsupported head product on %s (device %d/%d, src1 %s [%" PRId64 ", %" PRId64 "])",
                   dst->name, ctx.device, e->device, ggml_type_name(src1->type), src1->ne[0], src1->ne[1]);
    }

    const int64_t T64 = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (T64 <= 0 || dst->ne[1] != T64) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int64_t sd = (int64_t) (dst->nb[1] / sizeof(float));
    float * dst_ptr  = reinterpret_cast<float *>(dst->data);

    // Match baseline AI65NL activation & kernel path switches cleanly
    static const bool ai65_on          = hc_env_int("GGML_CUDA_AI65NL", 1) != 0;
    static const bool vf_master_on     = ai65_on && hc_env_int("GGML_CUDA_AI65NL_VERIFY_FAST", 1) != 0;
    static const bool vf_t1_prequant   = hc_env_int("GGML_CUDA_AI65NL_T1_PREQUANT", 1) != 0;
    static const int64_t vf_min_mk     = hc_env_i64("GGML_CUDA_AI65NL_T1_MIN_MK", (int64_t) (32LL * 1024 * 1024));
    static const bool a16_dp4a_on      = ai65_on && hc_env_int("GGML_CUDA_AI65NL_DECODE", 1) != 0 &&
                                         hc_env_int("GGML_CUDA_AI65NL_T1_V2", 1) != 0 &&
                                         hc_env_int("GGML_CUDA_AI65NL_T1_DP4A", 1) != 0;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(src1->data) & 15u) == 0u);
    const bool baseline_uses_vf = vf_master_on && (T64 > 1 || (vf_t1_prequant && (e->M * e->K >= vf_min_mk)));
    const bool t1_fp32_baseline = (T64 == 1) && !baseline_uses_vf && !(a16_dp4a_on && aligned16);

    // Automatic caller bypass: never write -inf / upper bounds into public logits if caller
    // reads full logits / logprobs / penalties / logit-bias / coupled seqs / top_k > configured TOPK.
    const int32_t req = ggml_get_op_params_i32(dst, 4);
    const bool bypass_for_caller =
        (req == -1) ||
        (req == -2 && e->top_k > 0) ||
        (req > 0 && e->top_k > 0 && req > e->top_k);

    if (T64 > HC_MAX_T || bypass_for_caller || (T64 > 1 && !vf_master_on) || t1_fp32_baseline) {
        hc_forward_full(ctx, e, src0, src1, dst_ptr, sd, T64, stream);
        if (T64 <= HC_MAX_T && g_hc_cnt) {
            k_hc_count<<<1, 1, 0, stream>>>(nullptr, e->n_cold_slabs, (int) T64, e->n_cold_slabs, g_hc_cnt);
        }
        return true;
    }

    // ---------------------------------------------------------------------------------------------
    // Verify / Decode Fast Path (T = 1..8)
    // ---------------------------------------------------------------------------------------------
    const int T = (int) T64;
    const int K = (int) e->K;
    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;

    ggml_cuda_pool_alloc<float>  y_hot(ctx.pool(), (size_t) e->N_hot * (size_t) T);
    ggml_cuda_pool_alloc<int8_t> qa(ctx.pool());
    ggml_cuda_pool_alloc<float>  sa(ctx.pool());
    int8_t * q_ptr = nullptr;
    float  * s_ptr = nullptr;
    bool is_s256   = false;

    const int nk = K >> 7;
    const bool use3 = ((nk % 4) != 0 && (nk % 3) == 0);
    const bool use8_base = (T == 1) && baseline_uses_vf && ((e->M / 16) < 410 && nk >= 32 && (nk % 8) == 0);
    const bool use8_hot  = (T == 1) && baseline_uses_vf && (e->n_hot_slabs < 410 && nk >= 32 && (nk % 8) == 0);
    const bool hot_via_vf_t1 = (T == 1) && baseline_uses_vf &&
                               ((int64_t) e->N_hot * (int64_t) K >= vf_min_mk) &&
                               (use8_hot == use8_base);

    if (T == 1 && baseline_uses_vf && !hot_via_vf_t1) {
        // Large M (>=32M) with smaller N_hot slice: use verify_fast's exact activation prep & WARPS
        // so retained hot logits & cold logits share identical quantized Xq/Xs and match baseline 0-ULP.
        ggml_cuda_ai65nl_verify_prep_s128(
            ctx, src1, reinterpret_cast<const float *>(src1->data), T, K, qa, sa, q_ptr, s_ptr, is_s256);
        if (use8_base) {
            constexpr int smem = HC_AI65_LUT_B + 8 * 16 * (int) sizeof(float);
            if (is_s256) k_hc_ai65_cold_t1<8, true,  false><<<e->n_hot_slabs, 8 * 32, smem, stream>>>(e->w_hot, q_ptr, s_ptr, nullptr, y_hot.get(), nullptr, nullptr, e->n_hot_slabs, K);
            else         k_hc_ai65_cold_t1<8, false, false><<<e->n_hot_slabs, 8 * 32, smem, stream>>>(e->w_hot, q_ptr, s_ptr, nullptr, y_hot.get(), nullptr, nullptr, e->n_hot_slabs, K);
        } else if (use3) {
            constexpr int smem = HC_AI65_LUT_B + 3 * 16 * (int) sizeof(float);
            if (is_s256) k_hc_ai65_cold_t1<3, true,  false><<<e->n_hot_slabs, 3 * 32, smem, stream>>>(e->w_hot, q_ptr, s_ptr, nullptr, y_hot.get(), nullptr, nullptr, e->n_hot_slabs, K);
            else         k_hc_ai65_cold_t1<3, false, false><<<e->n_hot_slabs, 3 * 32, smem, stream>>>(e->w_hot, q_ptr, s_ptr, nullptr, y_hot.get(), nullptr, nullptr, e->n_hot_slabs, K);
        } else {
            constexpr int smem = HC_AI65_LUT_B + 4 * 16 * (int) sizeof(float);
            if (is_s256) k_hc_ai65_cold_t1<4, true,  false><<<e->n_hot_slabs, 4 * 32, smem, stream>>>(e->w_hot, q_ptr, s_ptr, nullptr, y_hot.get(), nullptr, nullptr, e->n_hot_slabs, K);
            else         k_hc_ai65_cold_t1<4, false, false><<<e->n_hot_slabs, 4 * 32, smem, stream>>>(e->w_hot, q_ptr, s_ptr, nullptr, y_hot.get(), nullptr, nullptr, e->n_hot_slabs, K);
        }
    } else {
        ggml_tensor w_hot = *src0;
        w_hot.ne[1]    = e->N_hot;
        w_hot.nb[2]    = w_hot.nb[1] * (size_t) e->N_hot;
        w_hot.nb[3]    = w_hot.nb[2];
        w_hot.data     = const_cast<uint8_t *>(e->w_hot);
        w_hot.view_src = nullptr;
        w_hot.view_offs = 0;

        ggml_tensor y_hd = {};
        y_hd.type  = GGML_TYPE_F32;
        y_hd.ne[0] = e->N_hot; y_hd.ne[1] = src1->ne[1]; y_hd.ne[2] = src1->ne[2]; y_hd.ne[3] = src1->ne[3];
        y_hd.nb[0] = sizeof(float); y_hd.nb[1] = (size_t) e->N_hot * sizeof(float);
        y_hd.nb[2] = y_hd.nb[1] * (size_t) y_hd.ne[1]; y_hd.nb[3] = y_hd.nb[2] * (size_t) y_hd.ne[2];
        y_hd.data  = y_hot.get();

        // Executes exact same baseline path (a16 dp4a for T=1 <32M; verify_fast for T=2..8 or >=32M)
        ggml_cuda_mul_mat_ai65nl(ctx, &w_hot, src1, &y_hd);

        // Fetch (Xq, Xs) matching baseline: cache lookup allowed only when baseline uses verify_fast!
        ggml_cuda_ai65nl_verify_prep_s128(
            ctx, baseline_uses_vf ? src1 : nullptr,
            reinterpret_cast<const float *>(src1->data), T, K, qa, sa, q_ptr, s_ptr, is_s256);
    }

    // 3. Stage 1.5: Scatter hot logits -> dst, compute exact lower-bound tau[T] and x_eff subspace stats
    ggml_cuda_pool_alloc<hc_x_stats> stats(ctx.pool(), 1);
    ggml_cuda_pool_alloc<int32_t>    active_slabs(ctx.pool(), (size_t) e->n_cold_slabs);
    ggml_cuda_pool_alloc<int32_t>    d_cnt(ctx.pool(), 1);

    k_hc_prep_x_and_tau<<<T, 512, 0, stream>>>(
        y_hot.get(), e->d_hot_tok, dst_ptr, sd, (int) e->N_hot, e->top_k, e->delta,
        q_ptr, s_ptr, is_s256, K, e->R, e->d_Q_rot, stats.get(), d_cnt.get());

    // 4. Screen all cold slabs against exact subspace Cauchy-Schwarz bound
    switch (T) {
        case 1: launch_screen_cold_t<1>(e->R, stats.get(), *e, dst_ptr, sd, active_slabs.get(), d_cnt.get(), stream); break;
        case 2: launch_screen_cold_t<2>(e->R, stats.get(), *e, dst_ptr, sd, active_slabs.get(), d_cnt.get(), stream); break;
        case 3: launch_screen_cold_t<3>(e->R, stats.get(), *e, dst_ptr, sd, active_slabs.get(), d_cnt.get(), stream); break;
        case 4: launch_screen_cold_t<4>(e->R, stats.get(), *e, dst_ptr, sd, active_slabs.get(), d_cnt.get(), stream); break;
        case 5: launch_screen_cold_t<5>(e->R, stats.get(), *e, dst_ptr, sd, active_slabs.get(), d_cnt.get(), stream); break;
        case 6: launch_screen_cold_t<6>(e->R, stats.get(), *e, dst_ptr, sd, active_slabs.get(), d_cnt.get(), stream); break;
        case 7: launch_screen_cold_t<7>(e->R, stats.get(), *e, dst_ptr, sd, active_slabs.get(), d_cnt.get(), stream); break;
        case 8: launch_screen_cold_t<8>(e->R, stats.get(), *e, dst_ptr, sd, active_slabs.get(), d_cnt.get(), stream); break;
        default: GGML_ABORT("hotcold_head: invalid T");
    }

    // 5. Stage 2: Persistent conditional worker grid (immediate 0-read lazy-exit when *d_cnt == 0!)
    if (e->mode == 1) {
        launch_ai65_cold(e->w_cold, q_ptr, s_ptr, e->d_cold_tok, dst_ptr, sd,
                         active_slabs.get(), d_cnt.get(), e->n_cold_slabs, T, K, is_s256, nsm, stream);
    } else {
        ensure_outcold_lut(ctx.device);
        const int grid = std::max(1, std::min(e->n_cold_slabs, 8 * nsm));
        if (is_s256) {
            launch_outcold_t<true, true>(e->w_cold, q_ptr, s_ptr, e->d_cold_tok, dst_ptr, sd,
                                         active_slabs.get(), d_cnt.get(), e->n_cold_slabs, T, K, grid, stream);
        } else {
            launch_outcold_t<false, true>(e->w_cold, q_ptr, s_ptr, e->d_cold_tok, dst_ptr, sd,
                                          active_slabs.get(), d_cnt.get(), e->n_cold_slabs, T, K, grid, stream);
        }
    }

    if (g_hc_cnt) {
        k_hc_count<<<1, 1, 0, stream>>>(d_cnt.get(), 0, T, e->n_cold_slabs, g_hc_cnt);
    }

    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_hotcold_head_prepare(
        ggml_tensor   * t,
        int             mode,
        int             device,
        const int32_t * hot_ids,
        int64_t         n_hot_req,
        int             top_k,
        float           delta,
        int             subspace_r) {
    if (t == nullptr || t->buffer == nullptr || t->data == nullptr || (mode != 1 && mode != 2)) {
        return false;
    }
    const int64_t K = t->ne[0];
    const int64_t M = t->ne[1];
    if (t->type != GGML_TYPE_AI65NL || t->view_src != nullptr || t->ne[2] != 1 || t->ne[3] != 1 ||
            !ggml_is_contiguous(t) || K <= 0 || M < 32 || (K % AI65NL_SPAN) != 0 || (M % AI65NL_SLAB_ROWS) != 0) {
        GGML_LOG_WARN("[Q4-HOTCOLD-HEAD] %s: %s [%" PRId64 ", %" PRId64 "] is not eligible AI65NL\n",
                      __func__, ggml_type_name(t->type), K, M);
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        GGML_LOG_WARN("[Q4-HOTCOLD-HEAD] requires NVIDIA Ampere+ (sm_80+)\n");
        return false;
    }

    // Align N_hot to 16-row slabs inside [16, M - 16]
    int64_t N_hot = ((n_hot_req + 15) / 16) * 16;
    if (N_hot < 16) N_hot = 16;
    if (N_hot > M - 16) N_hot = M - 16;
    const int64_t N_cold = M - N_hot;
    const int R = (subspace_r <= 0) ? 0 : (subspace_r == 1 ? 1 : HC_MAX_R);

    const int n_thr = std::max(1, std::min<int>(8, (int) std::thread::hardware_concurrency()));
    const size_t ai65_slab_b = ai65nl_slab_bytes(K);
    const size_t nbytes_src  = (size_t) (M / AI65NL_SLAB_ROWS) * ai65_slab_b;
    const bool on_host       = ggml_backend_buffer_is_host(t->buffer);

    std::vector<uint8_t> orig_host;
    const uint8_t * src_bytes = nullptr;
    if (on_host) {
        src_bytes = reinterpret_cast<const uint8_t *>(t->data);
    } else {
        ggml_cuda_set_device(device);
        orig_host.resize(nbytes_src);
        CUDA_CHECK(cudaMemcpy(orig_host.data(), t->data, nbytes_src, cudaMemcpyDeviceToHost));
        src_bytes = orig_host.data();
    }

    // Build disjoint [hot_list (N_hot) | cold_list (N_cold)] covering 0..M-1 exactly once
    std::vector<uint8_t> is_hot((size_t) M, 0);
    std::vector<int32_t> hot_list;
    hot_list.reserve((size_t) N_hot);
    if (hot_ids != nullptr) {
        for (int64_t i = 0; i < n_hot_req && (int64_t) hot_list.size() < N_hot; ++i) {
            const int32_t id = hot_ids[i];
            if (id >= 0 && id < M && !is_hot[id]) {
                is_hot[id] = 1;
                hot_list.push_back(id);
            }
        }
    }
    for (int64_t id = 0; id < M && (int64_t) hot_list.size() < N_hot; ++id) {
        if (!is_hot[id]) {
            is_hot[id] = 1;
            hot_list.push_back((int32_t) id);
        }
    }
    std::vector<int32_t> cold_unsorted;
    cold_unsorted.reserve((size_t) N_cold);
    for (int64_t id = 0; id < M; ++id) {
        if (!is_hot[id]) {
            cold_unsorted.push_back((int32_t) id);
        }
    }
    GGML_ASSERT((int64_t) hot_list.size() == N_hot && (int64_t) cold_unsorted.size() == N_cold);

    const size_t hot_bytes = (size_t) (N_hot / AI65NL_SLAB_ROWS) * ai65_slab_b;
    std::vector<uint8_t> hot_buf(hot_bytes);
    if (!hotcold::permute_ai65nl_rows(src_bytes, hot_buf.data(), K, N_hot, M, hot_list.data(), n_thr)) {
        return false;
    }

    std::vector<uint8_t> cold_buf;
    std::vector<int32_t> cold_list(N_cold);
    hotcold::cold_subspace_meta meta;

    if (mode == 1) {
        // Zero-reencode AI65NL cold tail: compute subspace residuals on AI65NL cold rows, sort ascending by rho,
        // then permute AI65NL rows byte-for-byte into tight residual-norm slabs!
        hotcold::cold_subspace_meta tmp_meta;
        if (!hotcold::build_cold_subspace_meta(src_bytes, false, K, cold_unsorted.data(), N_cold, R, tmp_meta, n_thr)) {
            return false;
        }
        std::vector<int64_t> ord((size_t) N_cold);
        for (int64_t i = 0; i < N_cold; ++i) ord[i] = i;
        std::stable_sort(ord.begin(), ord.end(), [&](int64_t a, int64_t b) {
            return tmp_meta.rho[a] < tmp_meta.rho[b];
        });
        for (int64_t i = 0; i < N_cold; ++i) {
            cold_list[i] = cold_unsorted[ord[i]];
        }
        // Re-index tmp_meta according to sorted cold order (0 data recompute!)
        meta.R = tmp_meta.R;
        meta.K = tmp_meta.K;
        meta.N_cold = tmp_meta.N_cold;
        meta.Q_rot = std::move(tmp_meta.Q_rot);
        meta.rho.resize((size_t) N_cold);
        meta.fma_slack.resize((size_t) N_cold);
        if (R == 1) meta.alpha_f32.resize((size_t) N_cold);
        if (R > 1)  { meta.alpha_f16.resize((size_t) N_cold * (size_t) R); meta.delta.resize((size_t) N_cold); }
        if (R >= 1) meta.alpha_norm.resize((size_t) N_cold);
        for (int64_t i = 0; i < N_cold; ++i) {
            const int64_t s = ord[i];
            meta.rho[i]       = tmp_meta.rho[s];
            meta.fma_slack[i] = tmp_meta.fma_slack[s];
            if (R == 1) meta.alpha_f32[i] = tmp_meta.alpha_f32[s];
            if (R > 1) {
                memcpy(meta.alpha_f16.data() + (size_t) i * R,
                       tmp_meta.alpha_f16.data() + (size_t) s * R, (size_t) R * sizeof(uint16_t));
                meta.delta[i] = tmp_meta.delta[s];
            }
            if (R >= 1) meta.alpha_norm[i] = tmp_meta.alpha_norm[s];
        }

        const size_t cold_bytes = (size_t) (N_cold / AI65NL_SLAB_ROWS) * ai65_slab_b;
        cold_buf.resize(cold_bytes);
        if (!hotcold::permute_ai65nl_rows(src_bytes, cold_buf.data(), K, N_cold, M, cold_list.data(), n_thr)) {
            return false;
        }
    } else {
        // Mode 2 (OUTCOLD 2-bit cold tail): compute norms first to sort, pack OUTCOLD slabs, then build exact
        // bounds on the actual OUTCOLD weights so pruning is 100% exact wrt OUTCOLD logits.
        std::vector<float> tmp_norms((size_t) M);
        if (!hotcold::ai65nl_all_row_l2_norms(src_bytes, K, M, tmp_norms.data(), n_thr)) {
            return false;
        }
        std::vector<int64_t> ord((size_t) N_cold);
        for (int64_t i = 0; i < N_cold; ++i) ord[i] = i;
        std::stable_sort(ord.begin(), ord.end(), [&](int64_t a, int64_t b) {
            return tmp_norms[cold_unsorted[a]] < tmp_norms[cold_unsorted[b]];
        });
        for (int64_t i = 0; i < N_cold; ++i) {
            cold_list[i] = cold_unsorted[ord[i]];
        }
        const size_t ai_cold_bytes = (size_t) (N_cold / AI65NL_SLAB_ROWS) * ai65_slab_b;
        std::vector<uint8_t> ai_cold(ai_cold_bytes);
        if (!hotcold::permute_ai65nl_rows(src_bytes, ai_cold.data(), K, N_cold, M, cold_list.data(), n_thr)) {
            return false;
        }
        const int64_t n_cold_slabs = N_cold / AI65NL_SLAB_ROWS;
        const size_t outcold_slab_b = hotcold::outcold_slab_bytes(K);
        cold_buf.resize((size_t) n_cold_slabs * outcold_slab_b);
        std::atomic<int64_t> nxt{0};
        std::atomic<bool> ok{true};
        auto q_worker = [&]() {
            std::vector<float> rot((size_t) AI65NL_SLAB_ROWS * (size_t) K);
            for (int64_t s; (s = nxt.fetch_add(1, std::memory_order_relaxed)) < n_cold_slabs; ) {
                ai65nl_dequantize_slab_rotated(ai_cold.data() + (size_t) s * ai65_slab_b, rot.data(), K);
                if (!hotcold::outcold_quantize_slab_from_rotated(rot.data(), K, cold_buf.data() + (size_t) s * outcold_slab_b)) {
                    ok = false;
                    return;
                }
            }
        };
        std::vector<std::thread> th;
        for (int w = 1; w < n_thr; ++w) th.emplace_back(q_worker);
        q_worker();
        for (auto & w : th) w.join();
        if (!ok) {
            return false;
        }
        std::vector<int32_t> seq_cold((size_t) N_cold);
        for (int64_t i = 0; i < N_cold; ++i) seq_cold[i] = (int32_t) i;
        if (!hotcold::build_cold_subspace_meta(cold_buf.data(), true, K, seq_cold.data(), N_cold, R, meta, n_thr)) {
            return false;
        }
    }

    auto * e = new hc_entry{};
    e->t            = t;
    e->device       = device;
    e->mode         = mode;
    e->K            = K;
    e->M            = M;
    e->N_hot        = N_hot;
    e->N_cold       = N_cold;
    e->n_hot_slabs  = (int) (N_hot  / AI65NL_SLAB_ROWS);
    e->n_cold_slabs = (int) (N_cold / AI65NL_SLAB_ROWS);
    e->top_k        = top_k < 0 ? 0 : top_k;
    e->delta        = delta;
    e->R            = R;

    e->perm_to_tok.resize((size_t) M);
    e->tok_to_perm.resize((size_t) M);
    memcpy(e->perm_to_tok.data(), hot_list.data(), (size_t) N_hot * sizeof(int32_t));
    memcpy(e->perm_to_tok.data() + N_hot, cold_list.data(), (size_t) N_cold * sizeof(int32_t));
    for (int64_t p = 0; p < M; ++p) {
        e->tok_to_perm[e->perm_to_tok[p]] = (int32_t) p;
    }

    ggml_cuda_set_device(device);

    // 1. Allocate/sync global counters and constant LUT BEFORE allocating/mutating any per-tensor state.
    {
        std::lock_guard<std::mutex> lock(g_hc_mutex);
        if (g_hc_cnt == nullptr) {
            hc_counters * host_c = nullptr;
            if (cudaHostAlloc((void **) &host_c, sizeof(hc_counters),
                              cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                (void) cudaGetLastError();
                delete e;
                return false;
            }
            memset(host_c, 0, sizeof(hc_counters));
            hc_counters * dev_c = nullptr;
            if (cudaHostGetDevicePointer((void **) &dev_c, host_c, 0) != cudaSuccess || dev_c != host_c) {
                (void) cudaGetLastError();
                (void) cudaFreeHost(host_c);
                delete e;
                return false;
            }
            g_hc_cnt = host_c;
            if (!g_hc_atexit) {
                g_hc_atexit = true;
                atexit(hc_print_stats);
            }
        }
    }
    if (mode == 2) {
        ensure_outcold_lut(device);
    }

    // 2. Allocate & upload ALL screening metadata BEFORE touching t->buffer / t->data!
    auto pad16 = [](size_t v) { return (v + 15u) & ~size_t(15); };
    const size_t sz_hot_tok  = pad16((size_t) N_hot * sizeof(int32_t));
    const size_t sz_cold_tok = pad16((size_t) N_cold * sizeof(int32_t));
    const size_t sz_perm     = pad16((size_t) M * sizeof(int32_t));
    const size_t sz_Q        = (R > 0) ? pad16(meta.Q_rot.size() * sizeof(float)) : 0u;
    const size_t sz_alpha    = (R == 1) ? pad16(meta.alpha_f32.size() * sizeof(float))
                             : ((R > 1) ? pad16(meta.alpha_f16.size() * sizeof(uint16_t)) : 0u);
    const size_t sz_alnorm   = (R > 0) ? pad16(meta.alpha_norm.size() * sizeof(float)) : 0u;
    const size_t sz_delta    = (R > 1) ? pad16(meta.delta.size() * sizeof(float)) : 0u;
    const size_t sz_rho      = pad16(meta.rho.size() * sizeof(float));
    const size_t sz_fma      = pad16(meta.fma_slack.size() * sizeof(float));
    const size_t total_meta  = sz_hot_tok + sz_cold_tok + sz_perm + sz_Q + sz_alpha + sz_alnorm + sz_delta + sz_rho + sz_fma;

    std::vector<uint8_t> meta_host(total_meta, 0);
    size_t off = 0;
    auto push = [&](const void * src, size_t raw_bytes, size_t padded_bytes) -> size_t {
        const size_t cur = off;
        if (src && raw_bytes > 0) memcpy(meta_host.data() + cur, src, raw_bytes);
        off += padded_bytes;
        return cur;
    };
    const size_t o_ht  = push(hot_list.data(), (size_t) N_hot * sizeof(int32_t), sz_hot_tok);
    const size_t o_ct  = push(cold_list.data(), (size_t) N_cold * sizeof(int32_t), sz_cold_tok);
    const size_t o_pm  = push(e->perm_to_tok.data(), (size_t) M * sizeof(int32_t), sz_perm);
    const size_t o_Q   = (R > 0) ? push(meta.Q_rot.data(), meta.Q_rot.size() * sizeof(float), sz_Q) : 0u;
    const size_t o_al  = (R == 1) ? push(meta.alpha_f32.data(), meta.alpha_f32.size() * sizeof(float), sz_alpha)
                       : ((R > 1) ? push(meta.alpha_f16.data(), meta.alpha_f16.size() * sizeof(uint16_t), sz_alpha) : 0u);
    const size_t o_an  = (R > 0) ? push(meta.alpha_norm.data(), meta.alpha_norm.size() * sizeof(float), sz_alnorm) : 0u;
    const size_t o_dl  = (R > 1) ? push(meta.delta.data(), meta.delta.size() * sizeof(float), sz_delta) : 0u;
    const size_t o_rh  = push(meta.rho.data(), meta.rho.size() * sizeof(float), sz_rho);
    const size_t o_fm  = push(meta.fma_slack.data(), meta.fma_slack.size() * sizeof(float), sz_fma);

    if (cudaMalloc(&e->meta_dev, total_meta) != cudaSuccess ||
            cudaMemcpy(e->meta_dev, meta_host.data(), total_meta, cudaMemcpyHostToDevice) != cudaSuccess) {
        (void) cudaGetLastError();
        hc_free_entry(e);
        return false;
    }
    const uint8_t * mb = reinterpret_cast<const uint8_t *>(e->meta_dev);
    e->d_hot_tok     = reinterpret_cast<const int32_t *>(mb + o_ht);
    e->d_cold_tok    = reinterpret_cast<const int32_t *>(mb + o_ct);
    e->d_perm_to_tok = reinterpret_cast<const int32_t *>(mb + o_pm);
    e->d_Q_rot       = (R > 0) ? reinterpret_cast<const float *>(mb + o_Q)  : nullptr;
    e->d_cold_alpha  = (R > 0) ? reinterpret_cast<const void  *>(mb + o_al) : nullptr;
    e->d_cold_alnorm = (R > 0) ? reinterpret_cast<const float *>(mb + o_an) : nullptr;
    e->d_cold_delta  = (R > 1) ? reinterpret_cast<const float *>(mb + o_dl) : nullptr;
    e->d_cold_rho    = reinterpret_cast<const float *>(mb + o_rh);
    e->d_cold_fma    = reinterpret_cast<const float *>(mb + o_fm);

    // 3. Allocate & upload weights atomically BEFORE publishing t->buffer / t->data or returning true.
    size_t vram_saved_bytes = 0;
    const size_t total_wt = hot_buf.size() + cold_buf.size();
    if (on_host) {
        e->own_buf = ggml_backend_buft_alloc_buffer(ggml_backend_cuda_buffer_type(device), total_wt);
        if (!e->own_buf) {
            GGML_LOG_ERROR("[Q4-HOTCOLD-HEAD] failed to allocate %zu device bytes\n", total_wt);
            hc_free_entry(e);
            return false;
        }
        uint8_t * base = reinterpret_cast<uint8_t *>(ggml_backend_buffer_get_base(e->own_buf));
        if (cudaMemcpy(base, hot_buf.data(), hot_buf.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(base + hot_buf.size(), cold_buf.data(), cold_buf.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaDeviceSynchronize() != cudaSuccess) {
            (void) cudaGetLastError();
            hc_free_entry(e);
            return false;
        }
        e->w_hot  = base;
        e->w_cold = base + hot_buf.size();
        t->buffer = e->own_buf;
        t->data   = base;
        if (mode == 2 && nbytes_src > total_wt) {
            vram_saved_bytes = nbytes_src - total_wt;
        }
    } else {
        uint8_t * base = reinterpret_cast<uint8_t *>(t->data);
        CUDA_CHECK(cudaMemcpy(base, hot_buf.data(), hot_buf.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(base + hot_buf.size(), cold_buf.data(), cold_buf.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());
        e->w_hot  = base;
        e->w_cold = base + hot_buf.size();
    }

    {
        std::lock_guard<std::mutex> lock(g_hc_mutex);
        // Replace any stale entry sharing the same tensor pointer
        for (size_t i = 0; i < g_hc.size(); ++i) {
            if (g_hc[i]->t == t) {
                hc_free_entry(g_hc[i]);
                g_hc.erase(g_hc.begin() + (std::ptrdiff_t) i);
                break;
            }
        }
        g_hc.push_back(e);
        g_ggml_cuda_hotcold_head_on = true;
    }

    GGML_LOG_INFO("[Q4-HOTCOLD-HEAD] engaged: %s [%" PRId64 ", %" PRId64 "] CUDA%d mode=%d (%s) "
                  "N_hot=%" PRId64 " (%.1f%%) N_cold=%" PRId64 " R=%d %s meta=%.2f MiB%s\n",
                  t->name, K, M, device, mode,
                  mode == 1 ? "exact zero-reencode AI65NL" : "OUTCOLD 2.125-bpw cold tail",
                  N_hot, 100.0 * (double) N_hot / (double) M, N_cold, R,
                  e->top_k > 0 ? ("top-" + std::to_string(e->top_k)).c_str()
                               : ("mass delta=" + std::to_string(e->delta)).c_str(),
                  (double) total_meta / 1048576.0,
                  vram_saved_bytes > 0 ? (", saved " + std::to_string(vram_saved_bytes >> 20) + " MiB VRAM").c_str() : "");
    return true;
}

void ggml_cuda_hotcold_head_release(const ggml_tensor * t) {
    if (t == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_hc_mutex);
    for (size_t i = 0; i < g_hc.size(); ++i) {
        if (g_hc[i]->t == t) {
            hc_free_entry(g_hc[i]);
            g_hc.erase(g_hc.begin() + (ptrdiff_t) i);
            break;
        }
    }
    g_ggml_cuda_hotcold_head_on = !g_hc.empty();
}

bool ggml_cuda_hotcold_head_map_ids(
        const ggml_tensor * t,
        const int32_t     * orig_ids,
        int64_t             n_ids,
        int32_t           * out_rows,
        int64_t           * n_hot_out,
        int               * mode_out) {
    const hc_entry * e = hc_find(t);
    if (e == nullptr) {
        // [OUTCOLD] mode 3: every physical row is an intact AI8H row, only permuted
        if (ggml_cuda_outcold_map_ids(t, orig_ids, n_ids, out_rows, n_hot_out)) {
            if (mode_out) *mode_out = 3;
            return true;
        }
        return false;
    }
    if (n_hot_out) *n_hot_out = e->N_hot;
    if (mode_out)  *mode_out  = e->mode;
    if (orig_ids && out_rows) {
        for (int64_t i = 0; i < n_ids; ++i) {
            const int32_t id = orig_ids[i];
            if (id < 0 || id >= e->M) {
                return false;
            }
            out_rows[i] = e->tok_to_perm[id];
        }
    }
    return true;
}

#else // HIP / MUSA

bool ggml_cuda_hotcold_head_forward(ggml_backend_cuda_context &, ggml_tensor *) {
    return false;
}

bool ggml_cuda_hotcold_head_prepare(ggml_tensor *, int, int, const int32_t *, int64_t, int, float, int) {
    return false;
}

void ggml_cuda_hotcold_head_release(const ggml_tensor *) {}

bool ggml_cuda_hotcold_head_map_ids(const ggml_tensor *, const int32_t *, int64_t, int32_t *, int64_t *, int *) {
    return false;
}

#endif
