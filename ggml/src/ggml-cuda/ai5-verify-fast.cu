#include "ai5-verify-fast.cuh"
#include "ai4-kern.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace {

std::atomic<uint64_t> g_ai5vf_fires[4] = { {0}, {0}, {0}, {0} };

static int ai5vf_env_int(const char * name, int def) {
    const char * e = std::getenv(name);
    return (e != nullptr && e[0] != '\0') ? std::atoi(e) : def;
}

static bool ai5vf_sk_mode_enabled() {
    static const int v = ai5vf_env_int("GGML_CUDA_AI5_VERIFY_SK", 1);
    return v != 0;
}

static int ai5vf_sk_mode() {
    static const int v = ai5vf_env_int("GGML_CUDA_AI5_VERIFY_SK", 1);
    return v;
}

static bool ai5vf_group_enabled() {
    static const bool on = ai5vf_env_int("GGML_CUDA_AI5_VERIFY_GROUP", 1) != 0;
    return on;
}

static bool ai5vf_w2_enabled() {
    static const bool on = ai5vf_env_int("GGML_CUDA_AI5_VERIFY_W2", 0) != 0;
    return on;
}

static bool q4f_ai5_k2048_enabled() {
    static const bool on = ai5vf_env_int("GGML_CUDA_Q4F_AI5_K2048", 0) != 0;
    return on;
}

} // namespace

bool ggml_cuda_ai5_verify_fast_enabled() {
    static const bool on = ai5vf_env_int("GGML_CUDA_AI5_VERIFY_FAST", 1) != 0;
    return on;
}

bool ggml_cuda_ai5_verify_glu_enabled() {
    static const bool on =
        ggml_cuda_ai5_verify_fast_enabled() &&
        ai5vf_env_int("GGML_CUDA_AI5_VERIFY_GLU", 1) != 0;
    return on;
}

extern "C" GGML_BACKEND_API uint64_t ggml_cuda_ai5_verify_fast_fire_count(int which) {
    return g_ai5vf_fires[which & 3].load(std::memory_order_relaxed);
}

extern "C" GGML_BACKEND_API void ggml_cuda_ai5_verify_fast_reset_fire_count(void) {
    for (int i = 0; i < 4; ++i) {
        g_ai5vf_fires[i].store(0, std::memory_order_relaxed);
    }
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_ai5_verify_fast_try(
        ggml_backend_cuda_context &, const uint8_t *, const int8_t *, const float *, float *, int, int, int, int) {
    return false;
}

bool ggml_cuda_ai5_verify_fast_group_try(
        ggml_backend_cuda_context &, ggml_tensor * const *, int, const int8_t *, const float *, int, int, int) {
    return false;
}

void ggml_cuda_ai5_sk_free_ctx(const ggml_backend_cuda_context *) {}

#else

namespace ai5vf {

static constexpr int UB          = 1312; // 32 B d[16] + 16 * 80 B tiles (82 x 16B, 100% 16B-aligned)
static constexpr int U16         = UB / 16; // 82
static constexpr int TW          = 20;   // 4 * 5 uint32_t per 16x8 tile
static constexpr int SK_MAX_SLAB = 256;  // covers M <= 4096
static constexpr uint32_t MULT   = ai4k::lay_mul<ai4k::LAY_AIT5_U>(); // 0xAA73876Bu

static_assert(ai4k::u_bytes<ai4k::LAY_AIT5_U>() == UB && UB % 16 == 0, "AIT5_U unit bytes");

struct SkWorkspace {
    int          dev    = -1;
    cudaStream_t stream = nullptr;
    float      * part   = nullptr; // [SK_MAX_SLAB][2][8][16] = 256 KiB
    int32_t    * cnt    = nullptr; // [SK_MAX_SLAB] = 1 KiB (zeroed once on ctx stream; reset by finishing CTA)
};

static std::mutex g_sk_mu;
static std::unordered_map<const ggml_backend_cuda_context *, SkWorkspace> g_sk_ws;

static SkWorkspace get_sk_workspace(const ggml_backend_cuda_context & ctx, cudaStream_t stream) {
    const int device = ctx.device;
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || stream == nullptr) {
        return {};
    }
    {
        std::lock_guard<std::mutex> lk(g_sk_mu);
        auto it = g_sk_ws.find(&ctx);
        if (it != g_sk_ws.end()) {
            if (it->second.dev == device && it->second.stream == stream) {
                return it->second;
            }
            return {};
        }
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(stream, &cap_st);
    if (cap_err != cudaSuccess) {
        (void) cudaGetLastError();
        return {};
    }
    if (cap_st != cudaStreamCaptureStatusNone) {
        // Avoid synchronous malloc during CUDA graph capture; fall back cleanly to non-split-K.
        return {};
    }
#endif
    std::lock_guard<std::mutex> lk(g_sk_mu);
    auto it = g_sk_ws.find(&ctx);
    if (it != g_sk_ws.end()) {
        return (it->second.dev == device && it->second.stream == stream) ? it->second : SkWorkspace{};
    }
    const size_t part_bytes = (size_t) SK_MAX_SLAB * 2u * 128u * sizeof(float);
    const size_t cnt_bytes  = (size_t) SK_MAX_SLAB * sizeof(int32_t);
    float   * part = nullptr;
    int32_t * cnt  = nullptr;
    if (ggml_cuda_device_malloc((void **) &part, part_bytes, device) != cudaSuccess) {
        (void) cudaGetLastError();
        return {};
    }
    if (ggml_cuda_device_malloc((void **) &cnt, cnt_bytes, device) != cudaSuccess) {
        (void) cudaFree(part);
        (void) cudaGetLastError();
        return {};
    }
    // Zero counter on ctx's own stream: stream order guarantees visibility before any split-K launch on this ctx
    // without a device-wide sync (safe even if a peer context is capturing a CUDA graph).
    if (cudaMemsetAsync(cnt, 0, cnt_bytes, stream) != cudaSuccess) {
        (void) cudaFree(cnt);
        (void) cudaFree(part);
        (void) cudaGetLastError();
        return {};
    }
    const SkWorkspace ws{ device, stream, part, cnt };
    g_sk_ws.emplace(&ctx, ws);
    return ws;
}

struct GrpDesc {
    int n_grp;
    const uint8_t * W[8];
    float         * Y[8];
    int slab_end[8];
    int M_out[8];
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

static __device__ __forceinline__ uint64_t l2_evict_first() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}

static __device__ __forceinline__ void cp_async16_ef(void * dst, const void * src, uint64_t pol) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) pol;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(src) : "memory");
#else
    asm volatile(
        "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(src), "l"(pol) : "memory");
#endif
}

static __device__ __forceinline__ void cp_async16_ef_s(uint32_t smem_addr, const void * src, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) pol;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(src) : "memory");
#else
    asm volatile(
        "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(src), "l"(pol) : "memory");
#endif
}

static __device__ __forceinline__ uint32_t lds_u32(uint32_t smem_addr) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(smem_addr));
    return v;
}

static __device__ __forceinline__ uint16_t lds_u16(uint32_t smem_addr) {
    uint16_t v;
    asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(smem_addr));
    return v;
}

static __device__ __forceinline__ float ld_cg_f32(const float * p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
}

static __device__ __forceinline__ void st_cg_f32(float * p, float v) {
    asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}

static __device__ __forceinline__ void mma_s8_magic(
        int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, int magic) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(magic));
}

static __device__ __forceinline__ void mma_s8_acc(
        int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

#endif // __CUDA_ARCH__ >= 800

template <int WARPS>
constexpr __host__ __device__ int verify_smem_bytes() {
    constexpr int ring_b = WARPS * 2 * UB;
    constexpr int red_b  = (WARPS - 1) * 4 * 32 * 4;
    return ring_b > red_b ? ring_b : red_b;
}

// =================================================================================================
// KERNEL 1: AIT5_U Dense IMMA.16832.S8 Verify Kernel (T = 1..8, L2::evict_first, optional SPLIT_K=2)
// =================================================================================================
template <int XSH, int WARPS, bool SPLIT_K>
static __global__ void __launch_bounds__(WARPS * 32, (WARPS == 2) ? 12 : ((WARPS == 3) ? 8 : 6))
k_ai5_verify_imma(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        float         * __restrict__ sk_part,
        int32_t       * __restrict__ sk_cnt,
        int M,
        int N,
        int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint8_t smem[];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int slab = (int) blockIdx.x;
    const int nk   = K >> 7;
    const int xsn  = K >> (7 + XSH);
    const uint8_t * const W_slab = W + (int64_t) slab * nk * UB;

    int u_beg = 0;
    int u_end = nk;
    if constexpr (SPLIT_K) {
        const int half_u = nk >> 1;
        u_beg = (blockIdx.y == 0) ? 0 : half_u;
        u_end = (blockIdx.y == 0) ? half_u : nk;
    }

    const bool has_n  = (g < N);
    const int8_t * xr = Xq + (has_n ? (int64_t) g : 0) * K + t * 32;
    const int c0      = 2 * t;
    const int c1      = c0 + 1;
    const float * xs0 = (c0 < N) ? (Xs + (int64_t) c0 * xsn) : nullptr;
    const float * xs1 = (c1 < N) ? (Xs + (int64_t) c1 * xsn) : nullptr;

    uint8_t * const warp_ring = smem + warp * (2 * UB);
    const uint32_t * const tl0 = reinterpret_cast<const uint32_t *>(warp_ring + 32) + (t >> 1) * TW;
    const ai4k::k5win wa = ai4k::k5_win(g,     t & 1);
    const ai4k::k5win wb = ai4k::k5_win(g + 8, t & 1);
    const uint32_t * const pa0_s0 = tl0 + wa.w0;
    const uint32_t * const pa1_s0 = tl0 + wa.w1;
    const uint32_t * const pb0_s0 = tl0 + wb.w0;
    const uint32_t * const pb1_s0 = tl0 + wb.w1;

    auto load_unit = [&](int u, int stage) {
        const uint64_t pol = l2_evict_first();
        uint8_t       * dst = warp_ring + stage * UB;
        const uint8_t * src = W_slab + (int64_t) u * UB;
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int idx = r * 32 + lane;
            if (r < 2 || idx < U16) {
                cp_async16_ef(dst + idx * 16, src + idx * 16, pol);
            }
        }
        rq4::cp_async_commit();
    };

    auto ldx_u = [&](int u, uint4 & v0, uint4 & v1) {
        if (has_n && u < u_end) {
            const uint4 * src = reinterpret_cast<const uint4 *>(xr + (int64_t) u * 128);
            v0 = __ldg(src);
            v1 = __ldg(src + 1);
        } else {
            v0 = make_uint4(0u, 0u, 0u, 0u);
            v1 = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    constexpr int   MAGIC_I2F = 0x4B400000;
    constexpr float MAGIC_SUB = 12582912.0f;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    const int u0 = u_beg + warp;
    if (u0 < u_end) {
        load_unit(u0, 0);
    }
    uint4 nx0, nx1;
    ldx_u(u0, nx0, nx1);

    int stage = 0;
    for (int u = u0; u < u_end; u += WARPS) {
        const int u_next = u + WARPS;
        if (u_next < u_end) {
            load_unit(u_next, stage ^ 1);
            rq4::cp_async_wait<1>();
        } else {
            rq4::cp_async_wait<0>();
        }
        __syncwarp();

        const uint8_t * const unit_s = warp_ring + stage * UB;
        const half    * const sdw    = reinterpret_cast<const half *>(unit_s);
        const float d0 = __half2float(sdw[g]);
        const float d1 = __half2float(sdw[g + 8]);

        const uint4 x0 = nx0;
        const uint4 x1 = nx1;
        ldx_u(u_next, nx0, nx1);

        const int soff = stage * (UB / 4);
        int p[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int joff = soff + 4 * j * TW;
            const int boff = joff + 2 * TW;
            uint32_t a[4];
            a[0] = ai4k::levels4_k5<MULT>(__funnelshift_l(pa1_s0[joff], pa0_s0[joff], wa.sh));
            a[1] = ai4k::levels4_k5<MULT>(__funnelshift_l(pb1_s0[joff], pb0_s0[joff], wb.sh));
            a[2] = ai4k::levels4_k5<MULT>(__funnelshift_l(pa1_s0[boff], pa0_s0[boff], wa.sh));
            a[3] = ai4k::levels4_k5<MULT>(__funnelshift_l(pb1_s0[boff], pb0_s0[boff], wb.sh));
            const uint32_t b0 = (j == 0) ? x0.x : ((j == 1) ? x0.z : ((j == 2) ? x1.x : x1.z));
            const uint32_t b1 = (j == 0) ? x0.y : ((j == 1) ? x0.w : ((j == 2) ? x1.y : x1.w));
            if (j == 0) {
                mma_s8_magic(p, a, b0, b1, MAGIC_I2F);
            } else {
                mma_s8_acc(p, a, b0, b1);
            }
        }

        const int us = u >> XSH;
        const float dx0 = xs0 ? __ldg(xs0 + us) : 0.0f;
        const float dx1 = xs1 ? __ldg(xs1 + us) : 0.0f;
        acc[0] = __fmaf_rn(__int_as_float(p[0]) - MAGIC_SUB, d0 * dx0, acc[0]);
        acc[1] = __fmaf_rn(__int_as_float(p[1]) - MAGIC_SUB, d0 * dx1, acc[1]);
        acc[2] = __fmaf_rn(__int_as_float(p[2]) - MAGIC_SUB, d1 * dx0, acc[2]);
        acc[3] = __fmaf_rn(__int_as_float(p[3]) - MAGIC_SUB, d1 * dx1, acc[3]);

        stage ^= 1;
    }

    rq4::cp_async_wait<0>();
    __syncthreads();

    float * const red = reinterpret_cast<float *>(smem);
    if (warp > 0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            red[((warp - 1) * 4 + k) * 32 + lane] = acc[k];
        }
    }
    __syncthreads();

    if constexpr (!SPLIT_K) {
        if (warp == 0) {
#pragma unroll
            for (int w = 0; w < WARPS - 1; ++w) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    acc[k] += red[(w * 4 + k) * 32 + lane];
                }
            }
            const int r0 = slab * 16 + g;
            const int r1 = r0 + 8;
            if (c0 < N) {
                Y[(int64_t) c0 * M + r0] = acc[0];
                Y[(int64_t) c0 * M + r1] = acc[2];
            }
            if (c1 < N) {
                Y[(int64_t) c1 * M + r0] = acc[1];
                Y[(int64_t) c1 * M + r1] = acc[3];
            }
        }
    } else {
        const int sk = (int) blockIdx.y;
        float * const my_part = sk_part + ((int64_t) slab * 2 + sk) * 128;
        if (warp == 0) {
#pragma unroll
            for (int w = 0; w < WARPS - 1; ++w) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    acc[k] += red[(w * 4 + k) * 32 + lane];
                }
            }
            if (c0 < N) {
                st_cg_f32(&my_part[c0 * 16 + g],     acc[0]);
                st_cg_f32(&my_part[c0 * 16 + g + 8], acc[2]);
            }
            if (c1 < N) {
                st_cg_f32(&my_part[c1 * 16 + g],     acc[1]);
                st_cg_f32(&my_part[c1 * 16 + g + 8], acc[3]);
            }
        }
        __threadfence();
        __syncthreads();

        __shared__ int s_prev;
        if (tid == 0) {
            s_prev = atomicAdd(&sk_cnt[slab], 1);
        }
        __syncthreads();

        if (s_prev == 1) {
            if (tid == 0) {
                sk_cnt[slab] = 0;
            }
            const float * const p0 = sk_part + ((int64_t) slab * 2 + 0) * 128;
            const float * const p1 = sk_part + ((int64_t) slab * 2 + 1) * 128;
            for (int idx = tid; idx < N * 16; idx += WARPS * 32) {
                const int n_idx = idx >> 4;
                const int row   = idx & 15;
                Y[(int64_t) n_idx * M + slab * 16 + row] = ld_cg_f32(&p0[idx]) + ld_cg_f32(&p1[idx]);
            }
        }
    }
#else
    (void) W; (void) Xq; (void) Xs; (void) Y; (void) sk_part; (void) sk_cnt; (void) M; (void) N; (void) K;
#endif
}

// =================================================================================================
// KERNEL 2: Single-Launch Grouped AIT5_U IMMA.16832.S8 Dense Verify (up to 6 projections sharing src1)
// =================================================================================================
template <int XSH, int WARPS>
static __global__ void __launch_bounds__(WARPS * 32, (WARPS == 3) ? 8 : 6)
k_ai5_verify_imma_group(
        GrpDesc desc,
        const int8_t * __restrict__ Xq,
        const float  * __restrict__ Xs,
        int N,
        int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) uint8_t smem[];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int gslab = (int) blockIdx.x;
    int proj = 0;
    int prev_end = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < desc.n_grp && gslab >= desc.slab_end[j]) {
            proj     = j + 1;
            prev_end = desc.slab_end[j];
        }
    }
    if (proj >= desc.n_grp) {
        return;
    }
    const int slab  = gslab - prev_end;
    const int M_out = desc.M_out[proj];
    const uint8_t * const W = desc.W[proj];
    float         * const Y = desc.Y[proj];

    const int nk  = K >> 7;
    const int xsn = K >> (7 + XSH);
    const uint8_t * const W_slab = W + (int64_t) slab * nk * UB;

    const bool has_n  = (g < N);
    const int8_t * xr = Xq + (has_n ? (int64_t) g : 0) * K + t * 32;
    const int c0      = 2 * t;
    const int c1      = c0 + 1;
    const float * xs0 = (c0 < N) ? (Xs + (int64_t) c0 * xsn) : nullptr;
    const float * xs1 = (c1 < N) ? (Xs + (int64_t) c1 * xsn) : nullptr;

    uint8_t * const warp_ring = smem + warp * (2 * UB);
    const uint32_t * const tl0 = reinterpret_cast<const uint32_t *>(warp_ring + 32) + (t >> 1) * TW;
    const ai4k::k5win wa = ai4k::k5_win(g,     t & 1);
    const ai4k::k5win wb = ai4k::k5_win(g + 8, t & 1);
    const uint32_t * const pa0_s0 = tl0 + wa.w0;
    const uint32_t * const pa1_s0 = tl0 + wa.w1;
    const uint32_t * const pb0_s0 = tl0 + wb.w0;
    const uint32_t * const pb1_s0 = tl0 + wb.w1;

    auto load_unit = [&](int u, int stage) {
        const uint64_t pol = l2_evict_first();
        uint8_t       * dst = warp_ring + stage * UB;
        const uint8_t * src = W_slab + (int64_t) u * UB;
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const int idx = r * 32 + lane;
            if (r < 2 || idx < U16) {
                cp_async16_ef(dst + idx * 16, src + idx * 16, pol);
            }
        }
        rq4::cp_async_commit();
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

    constexpr int   MAGIC_I2F = 0x4B400000;
    constexpr float MAGIC_SUB = 12582912.0f;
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
            rq4::cp_async_wait<1>();
        } else {
            rq4::cp_async_wait<0>();
        }
        __syncwarp();

        const uint8_t * const unit_s = warp_ring + stage * UB;
        const half    * const sdw    = reinterpret_cast<const half *>(unit_s);
        const float d0 = __half2float(sdw[g]);
        const float d1 = __half2float(sdw[g + 8]);

        const uint4 x0 = nx0;
        const uint4 x1 = nx1;
        ldx_u(u_next, nx0, nx1);

        const int soff = stage * (UB / 4);
        int p[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int joff = soff + 4 * j * TW;
            const int boff = joff + 2 * TW;
            uint32_t a[4];
            a[0] = ai4k::levels4_k5<MULT>(__funnelshift_l(pa1_s0[joff], pa0_s0[joff], wa.sh));
            a[1] = ai4k::levels4_k5<MULT>(__funnelshift_l(pb1_s0[joff], pb0_s0[joff], wb.sh));
            a[2] = ai4k::levels4_k5<MULT>(__funnelshift_l(pa1_s0[boff], pa0_s0[boff], wa.sh));
            a[3] = ai4k::levels4_k5<MULT>(__funnelshift_l(pb1_s0[boff], pb0_s0[boff], wb.sh));
            const uint32_t b0 = (j == 0) ? x0.x : ((j == 1) ? x0.z : ((j == 2) ? x1.x : x1.z));
            const uint32_t b1 = (j == 0) ? x0.y : ((j == 1) ? x0.w : ((j == 2) ? x1.y : x1.w));
            if (j == 0) {
                mma_s8_magic(p, a, b0, b1, MAGIC_I2F);
            } else {
                mma_s8_acc(p, a, b0, b1);
            }
        }

        const int us = u >> XSH;
        const float dx0 = xs0 ? __ldg(xs0 + us) : 0.0f;
        const float dx1 = xs1 ? __ldg(xs1 + us) : 0.0f;
        acc[0] = __fmaf_rn(__int_as_float(p[0]) - MAGIC_SUB, d0 * dx0, acc[0]);
        acc[1] = __fmaf_rn(__int_as_float(p[1]) - MAGIC_SUB, d0 * dx1, acc[1]);
        acc[2] = __fmaf_rn(__int_as_float(p[2]) - MAGIC_SUB, d1 * dx0, acc[2]);
        acc[3] = __fmaf_rn(__int_as_float(p[3]) - MAGIC_SUB, d1 * dx1, acc[3]);

        stage ^= 1;
    }

    rq4::cp_async_wait<0>();
    __syncthreads();

    float * const red = reinterpret_cast<float *>(smem);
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
        const int r0 = slab * 16 + g;
        const int r1 = r0 + 8;
        if (c0 < N) {
            Y[(int64_t) c0 * M_out + r0] = acc[0];
            Y[(int64_t) c0 * M_out + r1] = acc[2];
        }
        if (c1 < N) {
            Y[(int64_t) c1 * M_out + r0] = acc[1];
            Y[(int64_t) c1 * M_out + r1] = acc[3];
        }
    }
#else
    (void) desc; (void) Xq; (void) Xs; (void) N; (void) K;
#endif
}

// =================================================================================================
// KERNEL 3: [Q4F-AI5-K2048] Opt-in compile-time K=2048 AIT5_U verify kernel (0-ULP bit-exact to
// k_ai5_verify_imma<XSH, 4, false>; eliminates W_slab/k5_win/stage rematerialization via 32-bit
// shared offsets, incrementing pointers, hoisted L2::evict_first policy, and 2-stage unroll).
// =================================================================================================
template <int XSH>
static __global__ void __launch_bounds__(128, 8)
k_ai5_verify_imma_k2048(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        int M,
        int N) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int WARPS = 4;
    constexpr int K     = 2048;
    constexpr int NK    = K >> 7;        // 16
    constexpr int XSN   = K >> (7 + XSH); // 8 (XSH=1) or 16 (XSH=0)
    constexpr int XSTEP = 4 >> XSH;      // 2 (XSH=1) or 4 (XSH=0)

    extern __shared__ __align__(16) uint8_t smem[];
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int slab = (int) blockIdx.x;

    const uint8_t * w_pf = W + ((int64_t) slab * NK + warp) * UB;
    const bool has_n     = (g < N);
    const int8_t * xr_pf = Xq + (has_n ? (int64_t) g : 0) * K + warp * 128 + t * 32;
    const int c0         = 2 * t;
    const int c1         = c0 + 1;
    const bool has_c0    = (c0 < N);
    const bool has_c1    = (c1 < N);
    const float * xs0_pf = Xs + (has_c0 ? (int64_t) c0 * XSN + (warp >> XSH) : 0);
    const float * xs1_pf = Xs + (has_c1 ? (int64_t) c1 * XSN + (warp >> XSH) : 0);

    const uint32_t s_ring0 = static_cast<uint32_t>(__cvta_generic_to_shared(smem + warp * (2 * UB)));
    const uint32_t s_sdw0  = s_ring0 + (uint32_t) (g * 2);
    const uint32_t s_tile0 = s_ring0 + 32u + (uint32_t) ((t >> 1) * TW * 4);
    const ai4k::k5win wa   = ai4k::k5_win(g,     t & 1);
    const ai4k::k5win wb   = ai4k::k5_win(g + 8, t & 1);
    // Pack all 4 byte offsets (< 80) into 1 register and both shifts (< 32) into 1 register so ptxas
    // does not rematerialize k5_win() (~40 insns/chunk) inside the hot loop under REG<=64.
    uint32_t w_pack  = (uint32_t) (wa.w0 * 4) | ((uint32_t) (wa.w1 * 4) << 8) |
                       ((uint32_t) (wb.w0 * 4) << 16) | ((uint32_t) (wb.w1 * 4) << 24);
    uint32_t sh_pack = (uint32_t) wa.sh | ((uint32_t) wb.sh << 8);
    asm("" : "+r"(w_pack), "+r"(sh_pack));
    const uint32_t s_ld0   = s_ring0 + (uint32_t) (lane * 16);
    const uint64_t pol     = l2_evict_first();

    auto load_stage = [&](uint32_t dst_off) {
        const uint8_t * src = w_pf + lane * 16;
        cp_async16_ef_s(dst_off,       src,       pol);
        cp_async16_ef_s(dst_off + 512, src + 512, pol);
        if (lane < U16 - 64) {
            cp_async16_ef_s(dst_off + 1024, src + 1024, pol);
        }
        rq4::cp_async_commit();
        w_pf += WARPS * UB;
    };

    auto ldx_next = [&](uint4 & v0, uint4 & v1) {
        if (has_n) {
            const uint4 * src = reinterpret_cast<const uint4 *>(xr_pf);
            v0 = __ldg(src);
            v1 = __ldg(src + 1);
        } else {
            v0 = make_uint4(0u, 0u, 0u, 0u);
            v1 = make_uint4(0u, 0u, 0u, 0u);
        }
        xr_pf += WARPS * 128;
    };

    constexpr int   MAGIC_I2F = 0x4B400000;
    constexpr float MAGIC_SUB = 12582912.0f;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    // Prologue: prefetch chunk 0 (stage 0) into 2-stage ring
    load_stage(s_ld0);
    uint4 nx0, nx1;
    ldx_next(nx0, nx1);

    auto compute_stage = [&](uint32_t st_b, bool do_ldx, const float * x0p, const float * x1p) {
        const uint16_t h0 = lds_u16(s_sdw0 + st_b);
        const uint16_t h1 = lds_u16(s_sdw0 + st_b + 16u);
        const float d0 = __half2float(__ushort_as_half(h0));
        const float d1 = __half2float(__ushort_as_half(h1));

        const uint4 x0 = nx0;
        const uint4 x1 = nx1;
        if (do_ldx) {
            ldx_next(nx0, nx1);
        }

        const uint32_t st_tile = s_tile0 + st_b;
        const uint32_t sa0 = st_tile + (w_pack & 0xFFu);
        const uint32_t sa1 = st_tile + ((w_pack >> 8) & 0xFFu);
        const uint32_t sb0 = st_tile + ((w_pack >> 16) & 0xFFu);
        const uint32_t sb1 = st_tile + (w_pack >> 24);
        const uint32_t sha = sh_pack & 0xFFu;
        const uint32_t shb = sh_pack >> 8;

        int p[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t joff = (uint32_t) (4 * j * TW * 4);
            const uint32_t boff = joff + (uint32_t) (2 * TW * 4);
            uint32_t a[4];
            a[0] = ai4k::levels4_k5<MULT>(__funnelshift_l(lds_u32(sa1 + joff), lds_u32(sa0 + joff), sha));
            a[1] = ai4k::levels4_k5<MULT>(__funnelshift_l(lds_u32(sb1 + joff), lds_u32(sb0 + joff), shb));
            a[2] = ai4k::levels4_k5<MULT>(__funnelshift_l(lds_u32(sa1 + boff), lds_u32(sa0 + boff), sha));
            a[3] = ai4k::levels4_k5<MULT>(__funnelshift_l(lds_u32(sb1 + boff), lds_u32(sb0 + boff), shb));
            const uint32_t b0 = (j == 0) ? x0.x : ((j == 1) ? x0.z : ((j == 2) ? x1.x : x1.z));
            const uint32_t b1 = (j == 0) ? x0.y : ((j == 1) ? x0.w : ((j == 2) ? x1.y : x1.w));
            if (j == 0) {
                mma_s8_magic(p, a, b0, b1, MAGIC_I2F);
            } else {
                mma_s8_acc(p, a, b0, b1);
            }
        }

        const float dx0 = has_c0 ? __ldg(x0p) : 0.0f;
        const float dx1 = has_c1 ? __ldg(x1p) : 0.0f;
        acc[0] = __fmaf_rn(__int_as_float(p[0]) - MAGIC_SUB, d0 * dx0, acc[0]);
        acc[1] = __fmaf_rn(__int_as_float(p[1]) - MAGIC_SUB, d0 * dx1, acc[1]);
        acc[2] = __fmaf_rn(__int_as_float(p[2]) - MAGIC_SUB, d1 * dx0, acc[2]);
        acc[3] = __fmaf_rn(__int_as_float(p[3]) - MAGIC_SUB, d1 * dx1, acc[3]);
    };

#pragma unroll 1
    for (int it = 0; it < 4; it += 2) {
        // Stage 0 (iter 0 or 2): launch stage 1 (iter 1 or 3), wait for stage 0
        if (it != 0) {
            __syncwarp();
        }
        load_stage(s_ld0 + (uint32_t) UB);
        rq4::cp_async_wait<1>();
        __syncwarp();
        compute_stage(0u, true, xs0_pf, xs1_pf);
        xs0_pf += XSTEP;
        xs1_pf += XSTEP;

        // Stage 1 (iter 1 or 3): if iter 1, launch stage 0 (iter 2) and wait<1>; else wait<0>
        if (it == 0) {
            __syncwarp();
            load_stage(s_ld0);
            rq4::cp_async_wait<1>();
        } else {
            rq4::cp_async_wait<0>();
        }
        __syncwarp();
        compute_stage((uint32_t) UB, it == 0, xs0_pf, xs1_pf);
        xs0_pf += XSTEP;
        xs1_pf += XSTEP;
    }

    __syncthreads();

    float * const red = reinterpret_cast<float *>(smem);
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
        const int r0 = slab * 16 + g;
        const int r1 = r0 + 8;
        if (c0 < N) {
            Y[(int64_t) c0 * M + r0] = acc[0];
            Y[(int64_t) c0 * M + r1] = acc[2];
        }
        if (c1 < N) {
            Y[(int64_t) c1 * M + r0] = acc[1];
            Y[(int64_t) c1 * M + r1] = acc[3];
        }
    }
#else
    (void) W; (void) Xq; (void) Xs; (void) Y; (void) M; (void) N;
#endif
}

} // namespace ai5vf

void ggml_cuda_ai5_sk_free_ctx(const ggml_backend_cuda_context * ctx) {
    if (ctx == nullptr) {
        return;
    }
    ai5vf::SkWorkspace ws{};
    {
        std::lock_guard<std::mutex> lk(ai5vf::g_sk_mu);
        auto it = ai5vf::g_sk_ws.find(ctx);
        if (it == ai5vf::g_sk_ws.end()) {
            return;
        }
        ws = it->second;
        ai5vf::g_sk_ws.erase(it);
    }
    if (ws.dev >= 0 && (ws.part != nullptr || ws.cnt != nullptr)) {
        ggml_cuda_set_device(ws.dev);
        if (ws.cnt  != nullptr) { (void) cudaFree(ws.cnt);  }
        if (ws.part != nullptr) { (void) cudaFree(ws.part); }
    }
}

bool ggml_cuda_ai5_verify_fast_try(
        ggml_backend_cuda_context & ctx,
        const uint8_t * W,
        const int8_t  * Xq,
        const float   * Xs,
        float         * Y,
        int             M,
        int             N,
        int             K,
        int             xsh) {
    if (!ggml_cuda_ai5_verify_fast_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    if (N < 1 || N > 8 || M <= 0 || (M & 15) != 0 || K <= 0 || (K & 127) != 0) {
        return false;
    }
    if (((uintptr_t) W & 15) != 0 || ((uintptr_t) Xq & 15) != 0) {
        return false;
    }

    const int nslabs = M >> 4;
    const int nk     = K >> 7;
    const int nsm    = ggml_cuda_info().devices[ctx.device].nsm;
    const int sk_m   = ai5vf_sk_mode();
    const bool want_sk = ai5vf_sk_mode_enabled() && (nk >= 8) && (nslabs <= ai5vf::SK_MAX_SLAB) &&
                         !ctx.scratch_borrowed && ctx.curr_stream_no == 0 &&
                         ((sk_m >= 2 && nslabs <= 256) || (sk_m == 1 && nslabs <= nsm));

    // Only replace ai4-decode-fast on single ops when we strictly beat it on RTX 3090:
    //   1) narrow-M SPLIT_K=2 wave fill (nslabs <= nsm, e.g. M <= 1312), OR
    //   2) large-weight L2::evict_first regime (weight footprint > 6 MiB L2, M*K >= 12M).
    // Medium shapes (e.g. 3072x2304, 2304x1152) stay on ai4-decode-fast's compile-time KT=2304/1152 path.
    const bool large_l2_bypass = ((int64_t) M * (int64_t) K >= 12LL * 1024 * 1024);
    if (!want_sk && !large_l2_bypass) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const ai5vf::SkWorkspace ws = want_sk ? ai5vf::get_sk_workspace(ctx, stream) : ai5vf::SkWorkspace{};
    const bool use_sk = (ws.part != nullptr && ws.cnt != nullptr);
    if (!use_sk && !large_l2_bypass) {
        return false;
    }

    const int eff_nk = use_sk ? (nk >> 1) : nk;
    const bool use_w3 = (eff_nk % 3 == 0 && eff_nk % 4 != 0);
    if (use_sk) {
        const dim3 grid((unsigned) nslabs, 2u);
        if (use_w3) {
            constexpr int smem = ai5vf::verify_smem_bytes<3>();
            if (xsh) ai5vf::k_ai5_verify_imma<1, 3, true><<<grid, 96, smem, stream>>>(W, Xq, Xs, Y, ws.part, ws.cnt, M, N, K);
            else     ai5vf::k_ai5_verify_imma<0, 3, true><<<grid, 96, smem, stream>>>(W, Xq, Xs, Y, ws.part, ws.cnt, M, N, K);
        } else {
            constexpr int smem = ai5vf::verify_smem_bytes<4>();
            if (xsh) ai5vf::k_ai5_verify_imma<1, 4, true><<<grid, 128, smem, stream>>>(W, Xq, Xs, Y, ws.part, ws.cnt, M, N, K);
            else     ai5vf::k_ai5_verify_imma<0, 4, true><<<grid, 128, smem, stream>>>(W, Xq, Xs, Y, ws.part, ws.cnt, M, N, K);
        }
        g_ai5vf_fires[1].fetch_add(1, std::memory_order_relaxed);
    } else {
        const dim3 grid((unsigned) nslabs);
        const bool use_w2 = ai5vf_w2_enabled() && (nk % 2 == 0) && (nslabs > nsm * 4);
        if (use_w2) {
            constexpr int smem = ai5vf::verify_smem_bytes<2>();
            if (xsh) ai5vf::k_ai5_verify_imma<1, 2, false><<<grid, 64, smem, stream>>>(W, Xq, Xs, Y, nullptr, nullptr, M, N, K);
            else     ai5vf::k_ai5_verify_imma<0, 2, false><<<grid, 64, smem, stream>>>(W, Xq, Xs, Y, nullptr, nullptr, M, N, K);
        } else if (use_w3) {
            constexpr int smem = ai5vf::verify_smem_bytes<3>();
            if (xsh) ai5vf::k_ai5_verify_imma<1, 3, false><<<grid, 96, smem, stream>>>(W, Xq, Xs, Y, nullptr, nullptr, M, N, K);
            else     ai5vf::k_ai5_verify_imma<0, 3, false><<<grid, 96, smem, stream>>>(W, Xq, Xs, Y, nullptr, nullptr, M, N, K);
        } else {
            constexpr int smem = ai5vf::verify_smem_bytes<4>();
            if (q4f_ai5_k2048_enabled() && K == 2048) {
                static std::atomic<int> logged{-1};
                if (ggml_log_once(logged)) {
                    GGML_LOG_WARN("[Q4F-AI5-K2048] engaged: compile-time K=2048 AIT5_U verify (M=%d N=%d xsh=%d)\n",
                                  M, N, xsh);
                }
                if (xsh) ai5vf::k_ai5_verify_imma_k2048<1><<<grid, 128, smem, stream>>>(W, Xq, Xs, Y, M, N);
                else     ai5vf::k_ai5_verify_imma_k2048<0><<<grid, 128, smem, stream>>>(W, Xq, Xs, Y, M, N);
            } else {
                if (xsh) ai5vf::k_ai5_verify_imma<1, 4, false><<<grid, 128, smem, stream>>>(W, Xq, Xs, Y, nullptr, nullptr, M, N, K);
                else     ai5vf::k_ai5_verify_imma<0, 4, false><<<grid, 128, smem, stream>>>(W, Xq, Xs, Y, nullptr, nullptr, M, N, K);
            }
        }
        g_ai5vf_fires[0].fetch_add(1, std::memory_order_relaxed);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_ai5_verify_fast_group_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * const       * dsts,
        int                         n,
        const int8_t              * Xq,
        const float               * Xs,
        int                         N,
        int                         K,
        int                         xsh) {
    if (!ggml_cuda_ai5_verify_fast_enabled() || !ai5vf_group_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    if (n < 2 || n > 8 || N < 1 || N > 8 || K <= 0 || (K & 127) != 0 || ((uintptr_t) Xq & 15) != 0) {
        return false;
    }

    ai5vf::GrpDesc desc = {};
    desc.n_grp = n;
    int total_slabs = 0;
    for (int j = 0; j < n; ++j) {
        const ggml_tensor * d = dsts[j];
        const ggml_tensor * w = d->src[0];
        if (((uintptr_t) w->data & 15) != 0 || w->ne[1] <= 0 || (w->ne[1] & 15) != 0) {
            return false;
        }
        desc.W[j]     = reinterpret_cast<const uint8_t *>(w->data);
        desc.Y[j]     = reinterpret_cast<float *>(d->data);
        desc.M_out[j] = (int) w->ne[1];
        total_slabs  += (int) (w->ne[1] >> 4);
        desc.slab_end[j] = total_slabs;
    }
    for (int j = n; j < 8; ++j) {
        desc.slab_end[j] = total_slabs;
    }

    const int nk = K >> 7;
    const bool use_w3 = (nk % 3 == 0 && nk % 4 != 0);
    cudaStream_t stream = ctx.stream();
    if (use_w3) {
        constexpr int smem = ai5vf::verify_smem_bytes<3>();
        if (xsh) ai5vf::k_ai5_verify_imma_group<1, 3><<<(unsigned) total_slabs, 96, smem, stream>>>(desc, Xq, Xs, N, K);
        else     ai5vf::k_ai5_verify_imma_group<0, 3><<<(unsigned) total_slabs, 96, smem, stream>>>(desc, Xq, Xs, N, K);
    } else {
        constexpr int smem = ai5vf::verify_smem_bytes<4>();
        if (xsh) ai5vf::k_ai5_verify_imma_group<1, 4><<<(unsigned) total_slabs, 128, smem, stream>>>(desc, Xq, Xs, N, K);
        else     ai5vf::k_ai5_verify_imma_group<0, 4><<<(unsigned) total_slabs, 128, smem, stream>>>(desc, Xq, Xs, N, K);
    }
    CUDA_CHECK(cudaGetLastError());
    g_ai5vf_fires[2].fetch_add(1, std::memory_order_relaxed);
    return true;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
