// =================================================================================================
// Multi-stage cp.async.cg.L2::evict_first Ampere (SM >= 8.0) low-bit verify kernels (N = 2..16)
//   - GGML_TYPE_AIT25V  (135): 2.508 bpw tail-biting V=2,k=5 register-hoisted word unpack (64r, K=256, 2-stage)
//   - GGML_TYPE_AIT3V2  (139): 3.001 bpw V=1,k=3 full-range u8 [0..252] bfe18+dp4a+imad decode
//                              (N<=4: 32r K=512 2-stage zero-seam; N>=5: 64r K=512 2-stage zero-seam;
//                               R=256 fallback: 64r K=256 3-stage)
//   - GGML_TYPE_AIT35V2 (140): 3.502 bpw V=2,k=7 full-range u8 [0..120] ih8+dp4a+imad decode
//                              (N<=4: 32r K=512 2-stage zero-seam; N>=5: 64r K=512 2-stage zero-seam;
//                               R=256 fallback: 64r K=256 3-stage)
//   - GGML_TYPE_AIT2V   (134): stays on the existing fast K=512 IMMA path (returns false here).
//
// Design notes:
//   - Shared XOR-swizzled activation slabs sXq (uint4) eliminate SMEM bank conflicts and cut
//     L2/DRAM activation reads 2x (32r) to 4x (64r).
//   - Weights stream with cp.async.cg.shared.global.L2::cache_hint (L2::evict_first) so shared
//     activations stay warm in L2.
//   - Pack four byte-sized dp4a sums via three IMAD instructions instead of PRMT instructions.
//   - Non-cooperative L2-coherent Split-K across CTAs (CUDA-graph-safe, zero grid.sync()).
//   - Kill switch: GGML_CUDA_AITVL_VERIFY_3STAGE=0 (respects LLAMA_DEFAULTS=legacy).
//   - Tuning overrides: GGML_CUDA_AITVL_V3S_KS=<n>,
//                       GGML_CUDA_AITVL_V3S_FMT=<bitmask (2=25V,4=3V2,8=35V2)>.
// =================================================================================================

#include "aitvl-verify-3stage.cuh"
#include "aitvl-prep-cache.cuh"
#include "aitvl-splitk.cuh"
#include "common.cuh"

#include <cuda_fp16.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace aitvl_v3s {

static inline bool env_v3s_enabled() {
    static const bool v = []() {
        const char * e = std::getenv("GGML_CUDA_AITVL_VERIFY_3STAGE");
        if (e && e[0] != '\0') {
            return std::atoi(e) != 0;
        }
        const char * d = std::getenv("LLAMA_DEFAULTS");
        return !(d && std::strcmp(d, "legacy") == 0);
    }();
    return v;
}

static inline int env_v3s_fmt_mask() {
    static const int v = []() {
        const char * e = std::getenv("GGML_CUDA_AITVL_V3S_FMT");
        if (e && e[0] != '\0') {
            return std::atoi(e);
        }
        return 2; // AIT25V only; AIT3V2/AIT35V2 use faster IH4_ALT 8w LB2 W_reg+SMEM_Xq kernels
    }();
    return v;
}

static inline int env_v3s_ks_override() {
    static const int v = []() {
        const char * e = std::getenv("GGML_CUDA_AITVL_V3S_KS");
        if (!e || !e[0]) return 0;
        const int n = std::atoi(e);
        return (n > 0) ? std::min(n, aitvl_sk::MAX_KSPLIT) : 0;
    }();
    return v;
}

// Configure maximum SMEM carveout to maximize concurrent CTAs/SM while keeping unused SMEM as L1.
template <typename KernelT>
static inline void configure_carveout(KernelT kern, int threads, std::atomic<uint32_t> & done_mask, cudaStream_t stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) return;
    const uint32_t bit = 1u << (unsigned) dev;
    if ((done_mask.load(std::memory_order_acquire) & bit) != 0u) return;
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) return;
    const void * fn = reinterpret_cast<const void *>(kern);
    (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, (int) cudaSharedmemCarveoutMaxShared);
    cudaFuncAttributes attr{};
    int ctas_max = 0, smem_sm = 0, reserved = 0;
    if (cudaFuncGetAttributes(&attr, fn) == cudaSuccess &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas_max, kern, threads, 0) == cudaSuccess &&
            cudaDeviceGetAttribute(&smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, dev) == cudaSuccess) {
        const int64_t need = (int64_t) ctas_max * ((int64_t) attr.sharedSizeBytes + (int64_t) reserved);
        if (smem_sm > 0 && need < smem_sm) {
            const int pct = (int) ((need * 100 + smem_sm - 1) / smem_sm);
            (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
            int ctas = 0;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&ctas, kern, threads, 0) == cudaSuccess && ctas < ctas_max) {
                (void) cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, (int) cudaSharedmemCarveoutMaxShared);
            }
        }
    }
    done_mask.fetch_or(bit, std::memory_order_release);
}

#if __CUDA_ARCH__ >= 800
static __device__ __forceinline__ uint32_t sm_u32(const void * p) {
    return (uint32_t) __cvta_generic_to_shared(p);
}
static __device__ __forceinline__ uint32_t shfr(uint32_t lo, uint32_t hi, uint32_t sh) {
    uint32_t d;
    asm("shf.r.wrap.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(lo), "r"(hi), "r"(sh));
    return d;
}
static __device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}
static __device__ __forceinline__ uint32_t dp4(uint32_t p) {
    uint32_t q;
    asm("dp4a.u32.s32 %0, %1, 0x01010101, 0;" : "=r"(q) : "r"(p));
    return q;
}
static __device__ __forceinline__ uint32_t bfe18(uint32_t x, uint32_t sh) {
    uint32_t d;
    asm("bfe.u32 %0, %1, %2, 18;" : "=r"(d) : "r"(x), "r"(sh));
    return d;
}
static __device__ __forceinline__ uint32_t pack_imad(uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) {
    return (q0 + q1 * 256u) + (q2 + q3 * 256u) * 65536u;
}
static __device__ __forceinline__ void mma_u8s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
static __device__ __forceinline__ uint64_t l2_evict_first_pol() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
static __device__ __forceinline__ void cp16_ef(void * sm, const void * g, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) pol;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(sm_u32(sm)), "l"(g) : "memory");
#else
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                 :: "r"(sm_u32(sm)), "l"(g), "l"(pol) : "memory");
#endif
}
static __device__ __forceinline__ void cp4_ef(void * sm, const void * g, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    (void) pol;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                 :: "r"(sm_u32(sm)), "l"(g) : "memory");
#else
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, %2;"
                 :: "r"(sm_u32(sm)), "l"(g), "l"(pol) : "memory");
#endif
}
static __device__ __forceinline__ void cp16_z(void * sm, const void * g, bool pred) {
    const int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(sm_u32(sm)), "l"(g), "r"(sz) : "memory");
}
static __device__ __forceinline__ void cp4_z(void * sm, const void * g, bool pred) {
    const int sz = pred ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;"
                 :: "r"(sm_u32(sm)), "l"(g), "r"(sz) : "memory");
}
static __device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int N> static __device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

static __device__ __forceinline__ uint32_t ih4_s4_25v(uint32_t st) {
    st &= AIT25V_MASK;
    const uint32_t p = st * AIT25V_K_MULT;
    return p - 15u * ((p >> 4) & 0x0F0F0F0Fu);
}
static __device__ __forceinline__ uint32_t ih4_q4_25v(uint32_t a, uint32_t b) {
    const uint32_t s0 = ih4_s4_25v(a), s1 = ih4_s4_25v(b);
    return prmt(s0, s1, 0x6420u) + prmt(s0, s1, 0x7531u);
}
static __device__ __forceinline__ uint32_t dq4_3v2_fast(uint32_t x) {
    const uint32_t p0 = (x & AIT3V2_MASK) * AIT3V2_K_MULT;
    const uint32_t d0 = p0 - 15u * ((p0 >> 4) & 0x0F0F0F0Fu);
    const uint32_t p1 = ((x >> 6) & AIT3V2_MASK) * AIT3V2_K_MULT;
    const uint32_t d1 = p1 - 15u * ((p1 >> 4) & 0x0F0F0F0Fu);
    return prmt(d0, d1, 0x5410u) + prmt(d0, d1, 0x7632u);
}
static __device__ __forceinline__ uint32_t dq4_35v2_fast(uint32_t x) {
    const uint32_t p0 = (x & AIT35V2_MASK) * AIT35V2_K_MULT;
    const uint32_t d0 = p0 - 15u * ((p0 >> 4) & 0x0F0F0F0Fu);
    const uint32_t p1 = ((x >> 7) & AIT35V2_MASK) * AIT35V2_K_MULT;
    const uint32_t d1 = p1 - 15u * ((p1 >> 4) & 0x0F0F0F0Fu);
    return prmt(d0, d1, 0x5410u) + prmt(d0, d1, 0x7632u);
}

template <int NTILES>
static __device__ __forceinline__ void stage_x256(
        uint4 (*sXq)[16], float * sXd, float * sXs,
        const int8_t * Xq, const float * Xd, const float * Xs,
        int N, int K, int n_h256, int ks, int tid) {
    constexpr int N_PAD = NTILES * 8;
    const int c16 = tid & 15, mr0 = tid >> 4, gk = (ks << 8) + (c16 << 4);
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int mr = mr0 + (nt << 3);
        const bool v = (mr < N);
        cp16_z(&sXq[mr][c16 ^ ((mr & 1) << 2)], v ? (const void *) (Xq + (size_t) mr * K + gk) : (const void *) Xq, v);
    }
    if (tid < N_PAD) {
        const bool v = (tid < N);
        const size_t off = v ? ((size_t) tid * n_h256 + ks) : 0u;
        cp4_z(&sXd[tid], Xd + off, v);
        cp4_z(&sXs[tid], Xs + off, v);
    }
}

template <int NTILES>
static __device__ __forceinline__ void stage_x512(
        uint4 (*sXq)[32], float (*sXd)[2], float (*sXs)[2],
        const int8_t * Xq, const float * Xd, const float * Xs,
        int N, int K, int n_h256, int blk, int tid) {
    constexpr int N_PAD = NTILES * 8;
    const int c32 = tid & 31, mr0 = tid >> 5, gk = (blk << 9) + (c32 << 4);
    #pragma unroll
    for (int i = 0; i < (N_PAD / 4); ++i) {
        const int mr = mr0 + (i << 2);
        const bool v = (mr < N);
        cp16_z(&sXq[mr][c32 ^ ((mr & 1) << 2)], v ? (const void *) (Xq + (size_t) mr * K + gk) : (const void *) Xq, v);
    }
    if (tid < N_PAD * 2) {
        const int tok = tid >> 1, h = tid & 1;
        const bool v = (tok < N);
        const size_t off = v ? ((size_t) tok * n_h256 + blk * 2 + h) : 0u;
        cp4_z(&sXd[tok][h], Xd + off, v);
        cp4_z(&sXs[tok][h], Xs + off, v);
    }
}

template <int NTILES, int SLABS, bool HAS_F16, bool HAS_F32>
static __device__ __forceinline__ void epi_splitk(
        float (&acc)[NTILES][4], const void * d_row,
        float * partials, uint32_t * locks, float * Y,
        int sl, int cta_m, bool ok, bool writer, int N, int64_t ldy,
        int s_id, int gid, int tid4, int k_id, int ksplit) {
    constexpr int N_PAD = NTILES * 8;
    const int r0 = gid, r1 = gid + 8, c0b = tid4 * 2;
    if (ksplit == 1) {
        if (ok && writer) {
            float sc0 = 1.0f, sc1 = 1.0f;
            if constexpr (HAS_F16) {
                sc0 = __half2float(__ldg((const half *) d_row + r0));
                sc1 = __half2float(__ldg((const half *) d_row + r1));
            } else if constexpr (HAS_F32) {
                sc0 = __ldg((const float *) d_row + r0);
                sc1 = __ldg((const float *) d_row + r1);
            }
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int c0 = nt * 8 + c0b, c1 = c0 + 1;
                if (c0 < N) { Y[(int64_t) c0 * ldy + sl * 16 + r0] = acc[nt][0] * sc0; Y[(int64_t) c0 * ldy + sl * 16 + r1] = acc[nt][2] * sc1; }
                if (c1 < N) { Y[(int64_t) c1 * ldy + sl * 16 + r0] = acc[nt][1] * sc0; Y[(int64_t) c1 * ldy + sl * 16 + r1] = acc[nt][3] * sc1; }
            }
        }
        return;
    }
    constexpr size_t SF = (size_t) N_PAD * 16u;
    constexpr size_t CF = (size_t) SLABS * SF;
    if (ok && writer) {
        float * kp = partials + ((size_t) cta_m * ksplit + k_id) * CF + (size_t) s_id * SF;
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int c0 = nt * 8 + c0b, c1 = c0 + 1;
            if (c0 < N) { aitvl_sk::st_cg_f32(kp + c0 * 16 + r0, acc[nt][0]); aitvl_sk::st_cg_f32(kp + c0 * 16 + r1, acc[nt][2]); }
            if (c1 < N) { aitvl_sk::st_cg_f32(kp + c1 * 16 + r0, acc[nt][1]); aitvl_sk::st_cg_f32(kp + c1 * 16 + r1, acc[nt][3]); }
        }
    }
    if (aitvl_sk::arrive_is_last(locks + cta_m, (uint32_t) ksplit) && ok && writer) {
        float sc0 = 1.0f, sc1 = 1.0f;
        if constexpr (HAS_F16) {
            sc0 = __half2float(__ldg((const half *) d_row + r0));
            sc1 = __half2float(__ldg((const half *) d_row + r1));
        } else if constexpr (HAS_F32) {
            sc0 = __ldg((const float *) d_row + r0);
            sc1 = __ldg((const float *) d_row + r1);
        }
        const float * tp = partials + (size_t) cta_m * ksplit * CF + (size_t) s_id * SF;
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int c0 = nt * 8 + c0b, c1 = c0 + 1;
            if (c0 < N) {
                float s0 = 0.0f, s1 = 0.0f;
                for (int kk = 0; kk < ksplit; ++kk) {
                    const float * p = tp + (size_t) kk * CF + c0 * 16;
                    s0 += aitvl_sk::ld_cg_f32(p + r0);
                    s1 += aitvl_sk::ld_cg_f32(p + r1);
                }
                Y[(int64_t) c0 * ldy + sl * 16 + r0] = s0 * sc0;
                Y[(int64_t) c0 * ldy + sl * 16 + r1] = s1 * sc1;
            }
            if (c1 < N) {
                float s0 = 0.0f, s1 = 0.0f;
                for (int kk = 0; kk < ksplit; ++kk) {
                    const float * p = tp + (size_t) kk * CF + c1 * 16;
                    s0 += aitvl_sk::ld_cg_f32(p + r0);
                    s1 += aitvl_sk::ld_cg_f32(p + r1);
                }
                Y[(int64_t) c1 * ldy + sl * 16 + r0] = s0 * sc0;
                Y[(int64_t) c1 * ldy + sl * 16 + r1] = s1 * sc1;
            }
        }
    }
}
#endif // __CUDA_ARCH__ >= 800

// =================================================================================================
// 1. AIT25V (2.508 bpw): 2-stage 4-warp 64-row K_SLAB=256 zero-seam word-hoisted IMMA kernel
// =================================================================================================
template <int RING_K, int NTILES>
static __global__ void __launch_bounds__(128, 4) k_25v_64r_256_s2(
        const uint8_t * __restrict__ W, const int8_t * __restrict__ Xq,
        const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ partials, uint32_t * __restrict__ locks,
        float * __restrict__ Y, int M, int N, int K, int64_t ldy, int n_seg) {
#if __CUDA_ARCH__ >= 800
    constexpr int STAGES = 2, N_PAD = NTILES * 8;
    constexpr int BLK_B = (RING_K == 512) ? (40 * 16 * 4) : (20 * 16 * 4);
    constexpr float NEG_C = -AIT25V_CENTRE;
    const int cta_m = blockIdx.x, k_id = blockIdx.z, ksplit = gridDim.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    const int n_slabs = M >> 4, sl = cta_m * 4 + warp;
    const bool ok = (sl < n_slabs);
    const int n_h256 = K >> 8;
    const int ks_beg = (n_h256 * k_id) / ksplit, ks_end = (n_h256 * (k_id + 1)) / ksplit;
    const size_t pay_b = (size_t) (K / RING_K) * (size_t) BLK_B;
    const uint8_t * slab_ptr = ok ? (W + (size_t) sl * (pay_b + (size_t) 16 * n_seg * 2u)) : nullptr;
    const half * sc0_p = ok ? (reinterpret_cast<const half *>(slab_ptr + pay_b) + (size_t) gid * n_seg) : nullptr;
    const half * sc1_p = ok ? (sc0_p + (size_t) 8 * n_seg) : nullptr;

    __shared__ __align__(16) uint4    sXq[STAGES][N_PAD][16];
    __shared__ __align__(16) float    sXd[STAGES][N_PAD];
    __shared__ __align__(16) float    sXs[STAGES][N_PAD];
    __shared__ __align__(16) uint32_t sW [STAGES][4][21][16];

    const uint64_t pol = l2_evict_first_pol();
    const int wi_tid4 = (tid4 == 0) ? 0 : (tid4 == 1) ? 1 : (tid4 == 2) ? 3 : 4;
    const uint32_t sh_tid4 = (tid4 == 0) ? 21u : (tid4 == 1) ? 29u : (tid4 == 2) ? 5u : 13u;
    const bool need_w2 = (tid4 < 2);

    auto issue = [&](int stg, int ks) {
        if (ks >= ks_end) { cp_commit(); return; }
        stage_x256<NTILES>(sXq[stg], sXd[stg], sXs[stg], Xq, Xd, Xs, N, K, n_h256, ks, tid);
        if (ok) {
            const int blk  = (RING_K == 512) ? (ks >> 1) : ks;
            const int hsel = (RING_K == 512) ? (ks & 1) : 0;
            const uint8_t * bp = slab_ptr + (size_t) blk * (size_t) BLK_B;
            const uint8_t * mp = bp + (size_t) hsel * 1280u;
            const int wrap_w = (RING_K == 512) ? (hsel ? 19 : 39) : 19;
            uint32_t * dm = &sW[stg][warp][1][0];
            cp16_ef(dm + (lane << 2),        mp + lane * 16u, pol);
            cp16_ef(dm + ((lane + 32) << 2), mp + (lane + 32) * 16u, pol);
            if (lane < 16) cp16_ef(dm + ((lane + 64) << 2), mp + (lane + 64) * 16u, pol);
            else if (lane < 20) {
                const int w4 = lane - 16;
                cp16_ef(&sW[stg][warp][0][w4 << 2], bp + (size_t) wrap_w * 64u + w4 * 16u, pol);
            }
        }
        cp_commit();
    };

    float acc[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

    issue(0, ks_beg);
    int cur = 0;
    #pragma unroll 1
    for (int ks = ks_beg; ks < ks_end; ++ks) {
        cp_wait<0>();
        __syncthreads();
        issue(cur ^ 1, ks + 1);
        if (ok) {
            const int x_swz = (gid & 1) << 2;
            int ci[NTILES][4];
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) ci[nt][0] = ci[nt][1] = ci[nt][2] = ci[nt][3] = 0;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int wi = p * 5 + wi_tid4;
                const uint32_t w0a = sW[cur][warp][wi][gid],     w0b = sW[cur][warp][wi + 1][gid],     w0c = need_w2 ? sW[cur][warp][wi + 2][gid]     : 0u;
                const uint32_t w1a = sW[cur][warp][wi][gid + 8], w1b = sW[cur][warp][wi + 1][gid + 8], w1c = need_w2 ? sW[cur][warp][wi + 2][gid + 8] : 0u;
                const uint32_t lo0 = shfr(w0a, w0b, sh_tid4), hi0 = shfr(w0b, w0c, sh_tid4);
                const uint32_t lo1 = shfr(w1a, w1b, sh_tid4), hi1 = shfr(w1b, w1c, sh_tid4);
                const uint32_t u02 = shfr(lo0, hi0, 20u), u03 = shfr(lo0, hi0, 30u);
                const uint32_t u12 = shfr(lo1, hi1, 20u), u13 = shfr(lo1, hi1, 30u);
                const uint32_t qa0[4] = {
                    ih4_q4_25v(lo0, lo0 >> 5), ih4_q4_25v(lo1, lo1 >> 5),
                    ih4_q4_25v(lo0 >> 10, lo0 >> 15), ih4_q4_25v(lo1 >> 10, lo1 >> 15)
                };
                const uint32_t qa1[4] = {
                    ih4_q4_25v(u02, u02 >> 5), ih4_q4_25v(u12, u12 >> 5),
                    ih4_q4_25v(u03, u03 >> 5), ih4_q4_25v(u13, u13 >> 5)
                };
                const int xu = ((p << 2) | tid4) ^ x_swz;
                #pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const uint4 qx = sXq[cur][nt * 8 + gid][xu];
                    mma_u8s8(ci[nt], qa0, qx.x, qx.y);
                    mma_u8s8(ci[nt], qa1, qx.z, qx.w);
                }
            }
            const int seg = ks >> 3;
            const float rs0 = __half2float(__ldg(sc0_p + seg));
            const float rs1 = __half2float(__ldg(sc1_p + seg));
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int c0 = nt * 8 + tid4 * 2, c1 = c0 + 1;
                if (c0 < N) {
                    const float xd = sXd[cur][c0], xs = sXs[cur][c0] * NEG_C;
                    acc[nt][0] = fmaf(rs0, fmaf((float) ci[nt][0], xd, xs), acc[nt][0]);
                    acc[nt][2] = fmaf(rs1, fmaf((float) ci[nt][2], xd, xs), acc[nt][2]);
                }
                if (c1 < N) {
                    const float xd = sXd[cur][c1], xs = sXs[cur][c1] * NEG_C;
                    acc[nt][1] = fmaf(rs0, fmaf((float) ci[nt][1], xd, xs), acc[nt][1]);
                    acc[nt][3] = fmaf(rs1, fmaf((float) ci[nt][3], xd, xs), acc[nt][3]);
                }
            }
        }
        cur ^= 1;
    }
    cp_wait<0>();
    epi_splitk<NTILES, 4, false, false>(acc, nullptr, partials, locks, Y, sl, cta_m, ok, true, N, ldy, warp, gid, tid4, k_id, ksplit);
#else
    (void) W; (void) Xq; (void) Xd; (void) Xs; (void) partials; (void) locks; (void) Y; (void) M; (void) N; (void) K; (void) ldy; (void) n_seg;
#endif
}

// =================================================================================================
// 2. AIT3V2 (3.001 bpw):
//    - 32r K_SLAB=512 2-stage zero-seam (2 warps/slab, fastest at N <= 4)
//    - 64r K_SLAB=512 2-stage zero-seam (1 slab/warp, fastest at N >= 5)
//    - 64r K_SLAB=256 3-stage (clean R=256 fallback)
// =================================================================================================
template <int NTILES>
static __global__ void __launch_bounds__(128, 4) k_3v2_32r_512_s2(
        const uint8_t * __restrict__ W, const int8_t * __restrict__ Xq,
        const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ partials, uint32_t * __restrict__ locks,
        float * __restrict__ Y, int M, int N, int K, int64_t ldy) {
#if __CUDA_ARCH__ >= 800
    constexpr int STAGES = 2, N_PAD = NTILES * 8, RW = 48, BLKB = 16 * RW * 4;
    constexpr float NEG_C = -AIT3V2_CENTRE;
    const int cta_m = blockIdx.x, k_id = blockIdx.z, ksplit = gridDim.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    const int sg = warp >> 1, hw = warp & 1;
    const int n_slabs = M >> 4, sl = cta_m * 2 + sg;
    const bool ok = (sl < n_slabs);
    const int n_blk = K >> 9, n_h256 = K >> 8;
    const int b0 = (n_blk * k_id) / ksplit, b1 = (n_blk * (k_id + 1)) / ksplit;
    const size_t pay_b = (size_t) n_blk * (size_t) BLKB;
    const uint8_t * slab_ptr = ok ? (W + (size_t) sl * (pay_b + 32u)) : nullptr;

    __shared__ __align__(16) uint4    sXq[STAGES][N_PAD][32];
    __shared__ __align__(16) float    sXd[STAGES][N_PAD][2];
    __shared__ __align__(16) float    sXs[STAGES][N_PAD][2];
    __shared__ __align__(16) uint32_t sW [STAGES][2][16][RW];
    const uint64_t pol = l2_evict_first_pol();
    const int t64 = tid & 63;

    auto issue = [&](int stg, int blk) {
        if (blk >= b1) { cp_commit(); return; }
        stage_x512<NTILES>(sXq[stg], sXd[stg], sXs[stg], Xq, Xd, Xs, N, K, n_h256, blk, tid);
        if (ok) {
            const uint8_t * src = slab_ptr + (size_t) blk * (size_t) BLKB;
            uint32_t * dst = &sW[stg][sg][0][0];
            cp16_ef(dst + (t64 << 2),         src + (size_t) t64 * 16u, pol);
            cp16_ef(dst + ((t64 + 64) << 2),  src + (size_t) (t64 + 64) * 16u, pol);
            cp16_ef(dst + ((t64 + 128) << 2), src + (size_t) (t64 + 128) * 16u, pol);
        }
        cp_commit();
    };

    float acc[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

    issue(0, b0);
    const int x_swz = (gid & 1) << 2, wb_base = hw * 24;
    const bool odd_t = (tid4 & 1) != 0;
    int cur = 0;
    #pragma unroll 1
    for (int blk = b0; blk < b1; ++blk) {
        cp_wait<0>();
        __syncthreads();
        issue(cur ^ 1, blk + 1);
        if (ok) {
            const uint32_t * r0 = sW[cur][sg][gid], * r1 = sW[cur][sg][gid + 8];
            int ci[NTILES][4];
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) ci[nt][0] = ci[nt][1] = ci[nt][2] = ci[nt][3] = 0;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int c = (p << 2) | tid4, wi = wb_base + ((c * 3) >> 1), wi2 = (wi + 2 == RW) ? 0 : (wi + 2);
                const uint32_t a0 = r0[wi], b0w = r0[wi + 1], c0 = r0[wi2];
                const uint32_t a1 = r1[wi], b1w = r1[wi + 1], c1 = r1[wi2];
                const uint32_t u00 = odd_t ? shfr(a0, b0w, 16u) : a0, u10 = odd_t ? shfr(b0w, c0, 16u) : b0w;
                const uint32_t u01 = odd_t ? shfr(a1, b1w, 16u) : a1, u11 = odd_t ? shfr(b1w, c1, 16u) : b1w;
                const uint32_t qa0[4] = { dq4_3v2_fast(u00), dq4_3v2_fast(u01), dq4_3v2_fast(shfr(u00, u10, 12u)), dq4_3v2_fast(shfr(u01, u11, 12u)) };
                const uint32_t qa1[4] = { dq4_3v2_fast(shfr(u00, u10, 24u)), dq4_3v2_fast(shfr(u01, u11, 24u)), dq4_3v2_fast(u10 >> 4u), dq4_3v2_fast(u11 >> 4u) };
                const int xu = (hw * 16 + c) ^ x_swz;
                #pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const uint4 qx = sXq[cur][nt * 8 + gid][xu];
                    mma_u8s8(ci[nt], qa0, qx.x, qx.y);
                    mma_u8s8(ci[nt], qa1, qx.z, qx.w);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int c0 = nt * 8 + tid4 * 2, c1 = c0 + 1;
                if (c0 < N) { const float xd = sXd[cur][c0][hw], xs = sXs[cur][c0][hw] * NEG_C; acc[nt][0] += fmaf((float) ci[nt][0], xd, xs); acc[nt][2] += fmaf((float) ci[nt][2], xd, xs); }
                if (c1 < N) { const float xd = sXd[cur][c1][hw], xs = sXs[cur][c1][hw] * NEG_C; acc[nt][1] += fmaf((float) ci[nt][1], xd, xs); acc[nt][3] += fmaf((float) ci[nt][3], xd, xs); }
            }
        }
        cur ^= 1;
    }
    cp_wait<0>();
    __syncthreads();
    float * s_red = reinterpret_cast<float *>(&sW[0][0][0][0]);
    if (ok && hw == 1) {
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int c0 = nt * 8 + tid4 * 2, c1 = c0 + 1;
            s_red[(sg * N_PAD + c0) * 16 + gid]     = acc[nt][0];
            s_red[(sg * N_PAD + c1) * 16 + gid]     = acc[nt][1];
            s_red[(sg * N_PAD + c0) * 16 + gid + 8] = acc[nt][2];
            s_red[(sg * N_PAD + c1) * 16 + gid + 8] = acc[nt][3];
        }
    }
    __syncthreads();
    if (ok && hw == 0) {
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int c0 = nt * 8 + tid4 * 2, c1 = c0 + 1;
            acc[nt][0] += s_red[(sg * N_PAD + c0) * 16 + gid];
            acc[nt][1] += s_red[(sg * N_PAD + c1) * 16 + gid];
            acc[nt][2] += s_red[(sg * N_PAD + c0) * 16 + gid + 8];
            acc[nt][3] += s_red[(sg * N_PAD + c1) * 16 + gid + 8];
        }
    }
    epi_splitk<NTILES, 2, true, false>(acc, ok ? (slab_ptr + pay_b) : nullptr, partials, locks, Y, sl, cta_m, ok, hw == 0, N, ldy, sg, gid, tid4, k_id, ksplit);
#else
    (void) W; (void) Xq; (void) Xd; (void) Xs; (void) partials; (void) locks; (void) Y; (void) M; (void) N; (void) K; (void) ldy;
#endif
}

template <int NTILES>
static __global__ void __launch_bounds__(128, 3) k_3v2_64r_512_s2(
        const uint8_t * __restrict__ W, const int8_t * __restrict__ Xq,
        const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ partials, uint32_t * __restrict__ locks,
        float * __restrict__ Y, int M, int N, int K, int64_t ldy) {
#if __CUDA_ARCH__ >= 800
    constexpr int STAGES = 2, N_PAD = NTILES * 8, RW = 48, BLKB = 16 * RW * 4;
    constexpr float NEG_C = -AIT3V2_CENTRE;
    const int cta_m = blockIdx.x, k_id = blockIdx.z, ksplit = gridDim.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    const int n_slabs = M >> 4, sl = cta_m * 4 + warp;
    const bool ok = (sl < n_slabs);
    const int n_blk = K >> 9, n_h256 = K >> 8;
    const int b0 = (n_blk * k_id) / ksplit, b1 = (n_blk * (k_id + 1)) / ksplit;
    const size_t pay_b = (size_t) n_blk * (size_t) BLKB;
    const uint8_t * slab_ptr = ok ? (W + (size_t) sl * (pay_b + 32u)) : nullptr;

    __shared__ __align__(16) uint4    sXq[STAGES][N_PAD][32];
    __shared__ __align__(16) float    sXd[STAGES][N_PAD][2];
    __shared__ __align__(16) float    sXs[STAGES][N_PAD][2];
    __shared__ __align__(16) uint32_t sW [STAGES][4][16][RW];
    const uint64_t pol = l2_evict_first_pol();

    auto issue = [&](int stg, int blk) {
        if (blk >= b1) { cp_commit(); return; }
        stage_x512<NTILES>(sXq[stg], sXd[stg], sXs[stg], Xq, Xd, Xs, N, K, n_h256, blk, tid);
        if (ok) {
            const uint8_t * src = slab_ptr + (size_t) blk * (size_t) BLKB;
            uint32_t * dst = &sW[stg][warp][0][0];
            #pragma unroll
            for (int q = 0; q < 6; ++q) {
                cp16_ef(dst + ((lane + q * 32) << 2), src + (size_t) (lane + q * 32) * 16u, pol);
            }
        }
        cp_commit();
    };

    float acc[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

    issue(0, b0);
    const int x_swz = (gid & 1) << 2;
    const bool odd_t = (tid4 & 1) != 0;
    int cur = 0;
    #pragma unroll 1
    for (int blk = b0; blk < b1; ++blk) {
        cp_wait<0>();
        __syncthreads();
        issue(cur ^ 1, blk + 1);
        if (ok) {
            const uint32_t * r0 = sW[cur][warp][gid], * r1 = sW[cur][warp][gid + 8];
            #pragma unroll
            for (int hw = 0; hw < 2; ++hw) {
                const int wb_base = hw * 24;
                int ci[NTILES][4];
                #pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) ci[nt][0] = ci[nt][1] = ci[nt][2] = ci[nt][3] = 0;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int c = (p << 2) | tid4, wi = wb_base + ((c * 3) >> 1), wi2 = (wi + 2 == RW) ? 0 : (wi + 2);
                    const uint32_t a0 = r0[wi], b0w = r0[wi + 1], c0 = r0[wi2];
                    const uint32_t a1 = r1[wi], b1w = r1[wi + 1], c1 = r1[wi2];
                    const uint32_t u00 = odd_t ? shfr(a0, b0w, 16u) : a0, u10 = odd_t ? shfr(b0w, c0, 16u) : b0w;
                    const uint32_t u01 = odd_t ? shfr(a1, b1w, 16u) : a1, u11 = odd_t ? shfr(b1w, c1, 16u) : b1w;
                    const uint32_t qa0[4] = { dq4_3v2_fast(u00), dq4_3v2_fast(u01), dq4_3v2_fast(shfr(u00, u10, 12u)), dq4_3v2_fast(shfr(u01, u11, 12u)) };
                    const uint32_t qa1[4] = { dq4_3v2_fast(shfr(u00, u10, 24u)), dq4_3v2_fast(shfr(u01, u11, 24u)), dq4_3v2_fast(u10 >> 4u), dq4_3v2_fast(u11 >> 4u) };
                    const int xu = (hw * 16 + c) ^ x_swz;
                    #pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const uint4 qx = sXq[cur][nt * 8 + gid][xu];
                        mma_u8s8(ci[nt], qa0, qx.x, qx.y);
                        mma_u8s8(ci[nt], qa1, qx.z, qx.w);
                    }
                }
                #pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int c0 = nt * 8 + tid4 * 2, c1 = c0 + 1;
                    if (c0 < N) { const float xd = sXd[cur][c0][hw], xs = sXs[cur][c0][hw] * NEG_C; acc[nt][0] += fmaf((float) ci[nt][0], xd, xs); acc[nt][2] += fmaf((float) ci[nt][2], xd, xs); }
                    if (c1 < N) { const float xd = sXd[cur][c1][hw], xs = sXs[cur][c1][hw] * NEG_C; acc[nt][1] += fmaf((float) ci[nt][1], xd, xs); acc[nt][3] += fmaf((float) ci[nt][3], xd, xs); }
                }
            }
        }
        cur ^= 1;
    }
    cp_wait<0>();
    epi_splitk<NTILES, 4, true, false>(acc, ok ? (slab_ptr + pay_b) : nullptr, partials, locks, Y, sl, cta_m, ok, true, N, ldy, warp, gid, tid4, k_id, ksplit);
#else
    (void) W; (void) Xq; (void) Xd; (void) Xs; (void) partials; (void) locks; (void) Y; (void) M; (void) N; (void) K; (void) ldy;
#endif
}

template <int NTILES>
static __global__ void __launch_bounds__(128, 3) k_3v2_64r_256_s3(
        const uint8_t * __restrict__ W, const int8_t * __restrict__ Xq,
        const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ partials, uint32_t * __restrict__ locks,
        float * __restrict__ Y, int M, int N, int K, int64_t ldy) {
#if __CUDA_ARCH__ >= 800
    constexpr int STAGES = 3, N_PAD = NTILES * 8, RW = 24, BLKB = 16 * RW * 4;
    constexpr float NEG_C = -AIT3V2_CENTRE;
    const int cta_m = blockIdx.x, k_id = blockIdx.z, ksplit = gridDim.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    const int n_slabs = M >> 4, sl = cta_m * 4 + warp;
    const bool ok = (sl < n_slabs);
    const int n_h256 = K >> 8;
    const int ks_beg = (n_h256 * k_id) / ksplit, ks_end = (n_h256 * (k_id + 1)) / ksplit;
    const size_t pay_b = (size_t) n_h256 * (size_t) BLKB;
    const uint8_t * slab_ptr = ok ? (W + (size_t) sl * (pay_b + 32u)) : nullptr;

    __shared__ __align__(16) uint4    sXq  [STAGES][N_PAD][16];
    __shared__ __align__(16) float    sXd  [STAGES][N_PAD];
    __shared__ __align__(16) float    sXs  [STAGES][N_PAD];
    __shared__ __align__(16) uint32_t sW   [STAGES][4][16][24];
    __shared__ __align__(16) uint32_t sSeam[STAGES][4][16];
    const uint64_t pol = l2_evict_first_pol();

    auto issue = [&](int stg, int ks) {
        if (ks >= ks_end) { cp_commit(); return; }
        stage_x256<NTILES>(sXq[stg], sXd[stg], sXs[stg], Xq, Xd, Xs, N, K, n_h256, ks, tid);
        if (ok) {
            const uint8_t * bptr = slab_ptr + (size_t) ks * (size_t) BLKB;
            uint32_t * dst = &sW[stg][warp][0][0];
            cp16_ef(dst + (lane << 2),         bptr + (size_t) lane * 16u, pol);
            cp16_ef(dst + ((lane + 32) << 2),  bptr + (size_t) (lane + 32) * 16u, pol);
            cp16_ef(dst + ((lane + 64) << 2),  bptr + (size_t) (lane + 64) * 16u, pol);
            if (lane < 16) cp4_ef(&sSeam[stg][warp][lane], bptr + (size_t) lane * RW * 4u, pol);
        }
        cp_commit();
    };

    float acc[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

    #pragma unroll
    for (int q = 0; q < STAGES - 1; ++q) issue(q, ks_beg + q);
    const bool odd_t = (tid4 & 1) != 0;
    int cur = 0;
    #pragma unroll 1
    for (int ks = ks_beg; ks < ks_end; ++ks) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        issue((cur == 0) ? (STAGES - 1) : (cur - 1), ks + STAGES - 1);
        if (ok) {
            const uint32_t * rw0 = sW[cur][warp][gid], * rw1 = sW[cur][warp][gid + 8];
            const uint32_t seam0 = sSeam[cur][warp][gid], seam1 = sSeam[cur][warp][gid + 8];
            const int x_swz = (gid & 1) << 2;
            int ci[NTILES][4];
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) ci[nt][0] = ci[nt][1] = ci[nt][2] = ci[nt][3] = 0;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int c = (p << 2) | tid4, wi = (c * 3) >> 1;
                const bool use_seam = (wi == 22);
                const uint32_t a0 = rw0[wi], b0 = rw0[wi + 1], c0 = use_seam ? seam0 : rw0[wi + 2];
                const uint32_t a1 = rw1[wi], b1 = rw1[wi + 1], c1 = use_seam ? seam1 : rw1[wi + 2];
                const uint32_t u00 = odd_t ? shfr(a0, b0, 16u) : a0, u10 = odd_t ? shfr(b0, c0, 16u) : b0;
                const uint32_t u01 = odd_t ? shfr(a1, b1, 16u) : a1, u11 = odd_t ? shfr(b1, c1, 16u) : b1;
                const uint32_t qa0[4] = { dq4_3v2_fast(u00), dq4_3v2_fast(u01), dq4_3v2_fast(shfr(u00, u10, 12u)), dq4_3v2_fast(shfr(u01, u11, 12u)) };
                const uint32_t qa1[4] = { dq4_3v2_fast(shfr(u00, u10, 24u)), dq4_3v2_fast(shfr(u01, u11, 24u)), dq4_3v2_fast(u10 >> 4u), dq4_3v2_fast(u11 >> 4u) };
                const int xu = c ^ x_swz;
                #pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const uint4 qx = sXq[cur][nt * 8 + gid][xu];
                    mma_u8s8(ci[nt], qa0, qx.x, qx.y);
                    mma_u8s8(ci[nt], qa1, qx.z, qx.w);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int c0 = nt * 8 + tid4 * 2, c1 = c0 + 1;
                if (c0 < N) { const float xd = sXd[cur][c0], xs = sXs[cur][c0] * NEG_C; acc[nt][0] += fmaf((float) ci[nt][0], xd, xs); acc[nt][2] += fmaf((float) ci[nt][2], xd, xs); }
                if (c1 < N) { const float xd = sXd[cur][c1], xs = sXs[cur][c1] * NEG_C; acc[nt][1] += fmaf((float) ci[nt][1], xd, xs); acc[nt][3] += fmaf((float) ci[nt][3], xd, xs); }
            }
        }
        cur = (cur == STAGES - 1) ? 0 : (cur + 1);
    }
    cp_wait<0>();
    epi_splitk<NTILES, 4, true, false>(acc, ok ? (slab_ptr + pay_b) : nullptr, partials, locks, Y, sl, cta_m, ok, true, N, ldy, warp, gid, tid4, k_id, ksplit);
#else
    (void) W; (void) Xq; (void) Xd; (void) Xs; (void) partials; (void) locks; (void) Y; (void) M; (void) N; (void) K; (void) ldy;
#endif
}

// =================================================================================================
// 3. AIT35V2 (3.502 bpw):
//    - 32r K_SLAB=512 2-stage zero-seam (2 warps/slab, fastest at N <= 4)
//    - 64r K_SLAB=512 2-stage zero-seam (1 slab/warp, fastest at N >= 5)
//    - 64r K_SLAB=256 3-stage (clean R=256 fallback)
// =================================================================================================
template <int NTILES>
static __global__ void __launch_bounds__(128, 4) k_35v2_32r_512_s2(
        const uint8_t * __restrict__ W, const int8_t * __restrict__ Xq,
        const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ partials, uint32_t * __restrict__ locks,
        float * __restrict__ Y, int M, int N, int K, int64_t ldy) {
#if __CUDA_ARCH__ >= 800
    constexpr int STAGES = 2, N_PAD = NTILES * 8, RW = 56, BLKB = 16 * RW * 4;
    constexpr float NEG_C = -AIT35V2_CENTRE;
    const int cta_m = blockIdx.x, k_id = blockIdx.z, ksplit = gridDim.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    const int sg = warp >> 1, hw = warp & 1;
    const int n_slabs = M >> 4, sl = cta_m * 2 + sg;
    const bool ok = (sl < n_slabs);
    const int n_blk = K >> 9, n_h256 = K >> 8;
    const int b0 = (n_blk * k_id) / ksplit, b1 = (n_blk * (k_id + 1)) / ksplit;
    const size_t pay_b = (size_t) n_blk * (size_t) BLKB;
    const uint8_t * slab_ptr = ok ? (W + (size_t) sl * (pay_b + 64u)) : nullptr;

    __shared__ __align__(16) uint4    sXq[STAGES][N_PAD][32];
    __shared__ __align__(16) float    sXd[STAGES][N_PAD][2];
    __shared__ __align__(16) float    sXs[STAGES][N_PAD][2];
    __shared__ __align__(16) uint32_t sW [STAGES][2][16][RW];
    const uint64_t pol = l2_evict_first_pol();
    const int t64 = tid & 63;

    auto issue = [&](int stg, int blk) {
        if (blk >= b1) { cp_commit(); return; }
        stage_x512<NTILES>(sXq[stg], sXd[stg], sXs[stg], Xq, Xd, Xs, N, K, n_h256, blk, tid);
        if (ok) {
            const uint8_t * src = slab_ptr + (size_t) blk * (size_t) BLKB;
            uint32_t * dst = &sW[stg][sg][0][0];
            cp16_ef(dst + (t64 << 2),         src + (size_t) t64 * 16u, pol);
            cp16_ef(dst + ((t64 + 64) << 2),  src + (size_t) (t64 + 64) * 16u, pol);
            cp16_ef(dst + ((t64 + 128) << 2), src + (size_t) (t64 + 128) * 16u, pol);
            if (t64 < 32) cp16_ef(dst + ((t64 + 192) << 2), src + (size_t) (t64 + 192) * 16u, pol);
        }
        cp_commit();
    };

    float acc[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

    issue(0, b0);
    const int x_swz = (gid & 1) << 2, wb_base = hw * 28;
    const uint32_t sh_t = ((4u - (uint32_t) tid4) & 3u) << 3;
    int cur = 0;
    #pragma unroll 1
    for (int blk = b0; blk < b1; ++blk) {
        cp_wait<0>();
        __syncthreads();
        issue(cur ^ 1, blk + 1);
        if (ok) {
            const uint32_t * r0 = sW[cur][sg][gid], * r1 = sW[cur][sg][gid + 8];
            int ci[NTILES][4];
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) ci[nt][0] = ci[nt][1] = ci[nt][2] = ci[nt][3] = 0;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int c = (p << 2) | tid4, wi = wb_base + ((c * 7) >> 2), wi2 = (wi + 2 == RW) ? 0 : (wi + 2);
                const uint32_t a0 = r0[wi], b0w = r0[wi + 1], c0 = r0[wi2];
                const uint32_t a1 = r1[wi], b1w = r1[wi + 1], c1 = r1[wi2];
                const uint32_t u00 = shfr(a0, b0w, sh_t), u10 = shfr(b0w, c0, sh_t), u20 = c0 >> sh_t;
                const uint32_t u01 = shfr(a1, b1w, sh_t), u11 = shfr(b1w, c1, sh_t), u21 = c1 >> sh_t;
                const uint32_t qa0[4] = { dq4_35v2_fast(u00), dq4_35v2_fast(u01), dq4_35v2_fast(shfr(u00, u10, 14u)), dq4_35v2_fast(shfr(u01, u11, 14u)) };
                const uint32_t qa1[4] = { dq4_35v2_fast(shfr(u00, u10, 28u)), dq4_35v2_fast(shfr(u01, u11, 28u)), dq4_35v2_fast(shfr(u10, u20, 10u)), dq4_35v2_fast(shfr(u11, u21, 10u)) };
                const int xu = (hw * 16 + c) ^ x_swz;
                #pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const uint4 qx = sXq[cur][nt * 8 + gid][xu];
                    mma_u8s8(ci[nt], qa0, qx.x, qx.y);
                    mma_u8s8(ci[nt], qa1, qx.z, qx.w);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int c0 = nt * 8 + tid4 * 2, c1 = c0 + 1;
                if (c0 < N) { const float xd = sXd[cur][c0][hw], xs = sXs[cur][c0][hw] * NEG_C; acc[nt][0] += fmaf((float) ci[nt][0], xd, xs); acc[nt][2] += fmaf((float) ci[nt][2], xd, xs); }
                if (c1 < N) { const float xd = sXd[cur][c1][hw], xs = sXs[cur][c1][hw] * NEG_C; acc[nt][1] += fmaf((float) ci[nt][1], xd, xs); acc[nt][3] += fmaf((float) ci[nt][3], xd, xs); }
            }
        }
        cur ^= 1;
    }
    cp_wait<0>();
    __syncthreads();
    float * s_red = reinterpret_cast<float *>(&sW[0][0][0][0]);
    if (ok && hw == 1) {
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int c0 = nt * 8 + tid4 * 2, c1 = c0 + 1;
            s_red[(sg * N_PAD + c0) * 16 + gid]     = acc[nt][0];
            s_red[(sg * N_PAD + c1) * 16 + gid]     = acc[nt][1];
            s_red[(sg * N_PAD + c0) * 16 + gid + 8] = acc[nt][2];
            s_red[(sg * N_PAD + c1) * 16 + gid + 8] = acc[nt][3];
        }
    }
    __syncthreads();
    if (ok && hw == 0) {
        #pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int c0 = nt * 8 + tid4 * 2, c1 = c0 + 1;
            acc[nt][0] += s_red[(sg * N_PAD + c0) * 16 + gid];
            acc[nt][1] += s_red[(sg * N_PAD + c1) * 16 + gid];
            acc[nt][2] += s_red[(sg * N_PAD + c0) * 16 + gid + 8];
            acc[nt][3] += s_red[(sg * N_PAD + c1) * 16 + gid + 8];
        }
    }
    epi_splitk<NTILES, 2, false, true>(acc, ok ? (slab_ptr + pay_b) : nullptr, partials, locks, Y, sl, cta_m, ok, hw == 0, N, ldy, sg, gid, tid4, k_id, ksplit);
#else
    (void) W; (void) Xq; (void) Xd; (void) Xs; (void) partials; (void) locks; (void) Y; (void) M; (void) N; (void) K; (void) ldy;
#endif
}

template <int NTILES>
static __global__ void __launch_bounds__(128, 3) k_35v2_64r_512_s2(
        const uint8_t * __restrict__ W, const int8_t * __restrict__ Xq,
        const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ partials, uint32_t * __restrict__ locks,
        float * __restrict__ Y, int M, int N, int K, int64_t ldy) {
#if __CUDA_ARCH__ >= 800
    constexpr int STAGES = 2, N_PAD = NTILES * 8, RW = 56, BLKB = 16 * RW * 4;
    constexpr float NEG_C = -AIT35V2_CENTRE;
    const int cta_m = blockIdx.x, k_id = blockIdx.z, ksplit = gridDim.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    const int n_slabs = M >> 4, sl = cta_m * 4 + warp;
    const bool ok = (sl < n_slabs);
    const int n_blk = K >> 9, n_h256 = K >> 8;
    const int b0 = (n_blk * k_id) / ksplit, b1 = (n_blk * (k_id + 1)) / ksplit;
    const size_t pay_b = (size_t) n_blk * (size_t) BLKB;
    const uint8_t * slab_ptr = ok ? (W + (size_t) sl * (pay_b + 64u)) : nullptr;

    __shared__ __align__(16) uint4    sXq[STAGES][N_PAD][32];
    __shared__ __align__(16) float    sXd[STAGES][N_PAD][2];
    __shared__ __align__(16) float    sXs[STAGES][N_PAD][2];
    __shared__ __align__(16) uint32_t sW [STAGES][4][16][RW];
    const uint64_t pol = l2_evict_first_pol();

    auto issue = [&](int stg, int blk) {
        if (blk >= b1) { cp_commit(); return; }
        stage_x512<NTILES>(sXq[stg], sXd[stg], sXs[stg], Xq, Xd, Xs, N, K, n_h256, blk, tid);
        if (ok) {
            const uint8_t * src = slab_ptr + (size_t) blk * (size_t) BLKB;
            uint32_t * dst = &sW[stg][warp][0][0];
            #pragma unroll
            for (int q = 0; q < 7; ++q) {
                cp16_ef(dst + ((lane + q * 32) << 2), src + (size_t) (lane + q * 32) * 16u, pol);
            }
        }
        cp_commit();
    };

    float acc[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

    issue(0, b0);
    const int x_swz = (gid & 1) << 2;
    const uint32_t sh_t = ((4u - (uint32_t) tid4) & 3u) << 3;
    int cur = 0;
    #pragma unroll 1
    for (int blk = b0; blk < b1; ++blk) {
        cp_wait<0>();
        __syncthreads();
        issue(cur ^ 1, blk + 1);
        if (ok) {
            const uint32_t * r0 = sW[cur][warp][gid], * r1 = sW[cur][warp][gid + 8];
            #pragma unroll
            for (int hw = 0; hw < 2; ++hw) {
                const int wb_base = hw * 28;
                int ci[NTILES][4];
                #pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) ci[nt][0] = ci[nt][1] = ci[nt][2] = ci[nt][3] = 0;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int c = (p << 2) | tid4, wi = wb_base + ((c * 7) >> 2), wi2 = (wi + 2 == RW) ? 0 : (wi + 2);
                    const uint32_t a0 = r0[wi], b0w = r0[wi + 1], c0 = r0[wi2];
                    const uint32_t a1 = r1[wi], b1w = r1[wi + 1], c1 = r1[wi2];
                    const uint32_t u00 = shfr(a0, b0w, sh_t), u10 = shfr(b0w, c0, sh_t), u20 = c0 >> sh_t;
                    const uint32_t u01 = shfr(a1, b1w, sh_t), u11 = shfr(b1w, c1, sh_t), u21 = c1 >> sh_t;
                    const uint32_t qa0[4] = { dq4_35v2_fast(u00), dq4_35v2_fast(u01), dq4_35v2_fast(shfr(u00, u10, 14u)), dq4_35v2_fast(shfr(u01, u11, 14u)) };
                    const uint32_t qa1[4] = { dq4_35v2_fast(shfr(u00, u10, 28u)), dq4_35v2_fast(shfr(u01, u11, 28u)), dq4_35v2_fast(shfr(u10, u20, 10u)), dq4_35v2_fast(shfr(u11, u21, 10u)) };
                    const int xu = (hw * 16 + c) ^ x_swz;
                    #pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const uint4 qx = sXq[cur][nt * 8 + gid][xu];
                        mma_u8s8(ci[nt], qa0, qx.x, qx.y);
                        mma_u8s8(ci[nt], qa1, qx.z, qx.w);
                    }
                }
                #pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int c0 = nt * 8 + tid4 * 2, c1 = c0 + 1;
                    if (c0 < N) { const float xd = sXd[cur][c0][hw], xs = sXs[cur][c0][hw] * NEG_C; acc[nt][0] += fmaf((float) ci[nt][0], xd, xs); acc[nt][2] += fmaf((float) ci[nt][2], xd, xs); }
                    if (c1 < N) { const float xd = sXd[cur][c1][hw], xs = sXs[cur][c1][hw] * NEG_C; acc[nt][1] += fmaf((float) ci[nt][1], xd, xs); acc[nt][3] += fmaf((float) ci[nt][3], xd, xs); }
                }
            }
        }
        cur ^= 1;
    }
    cp_wait<0>();
    epi_splitk<NTILES, 4, false, true>(acc, ok ? (slab_ptr + pay_b) : nullptr, partials, locks, Y, sl, cta_m, ok, true, N, ldy, warp, gid, tid4, k_id, ksplit);
#else
    (void) W; (void) Xq; (void) Xd; (void) Xs; (void) partials; (void) locks; (void) Y; (void) M; (void) N; (void) K; (void) ldy;
#endif
}

template <int NTILES>
static __global__ void __launch_bounds__(128, 3) k_35v2_64r_256_s3(
        const uint8_t * __restrict__ W, const int8_t * __restrict__ Xq,
        const float * __restrict__ Xd, const float * __restrict__ Xs,
        float * __restrict__ partials, uint32_t * __restrict__ locks,
        float * __restrict__ Y, int M, int N, int K, int64_t ldy) {
#if __CUDA_ARCH__ >= 800
    constexpr int STAGES = 3, N_PAD = NTILES * 8, RW = 28, BLKB = 16 * RW * 4;
    constexpr float NEG_C = -AIT35V2_CENTRE;
    const int cta_m = blockIdx.x, k_id = blockIdx.z, ksplit = gridDim.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tid4 = lane & 3;
    const int n_slabs = M >> 4, sl = cta_m * 4 + warp;
    const bool ok = (sl < n_slabs);
    const int n_h256 = K >> 8;
    const int ks_beg = (n_h256 * k_id) / ksplit, ks_end = (n_h256 * (k_id + 1)) / ksplit;
    const size_t pay_b = (size_t) n_h256 * (size_t) BLKB;
    const uint8_t * slab_ptr = ok ? (W + (size_t) sl * (pay_b + 64u)) : nullptr;

    __shared__ __align__(16) uint4    sXq  [STAGES][N_PAD][16];
    __shared__ __align__(16) float    sXd  [STAGES][N_PAD];
    __shared__ __align__(16) float    sXs  [STAGES][N_PAD];
    __shared__ __align__(16) uint32_t sW   [STAGES][4][16][28];
    __shared__ __align__(16) uint32_t sSeam[STAGES][4][16];
    const uint64_t pol = l2_evict_first_pol();
    const int w_r0 = lane >> 2, w_c4 = lane & 3, w_c4_off = w_c4 << 2;
    const uint32_t sh_t = ((4u - (uint32_t) tid4) & 3u) << 3;

    auto issue = [&](int stg, int ks) {
        if (ks >= ks_end) { cp_commit(); return; }
        stage_x256<NTILES>(sXq[stg], sXd[stg], sXs[stg], Xq, Xd, Xs, N, K, n_h256, ks, tid);
        if (ok) {
            const uint8_t * bptr = slab_ptr + (size_t) ks * (size_t) BLKB;
            const uint32_t * p0 = reinterpret_cast<const uint32_t *>(bptr + (size_t) w_r0 * RW * 4u) + w_c4_off;
            const uint32_t * p1 = reinterpret_cast<const uint32_t *>(bptr + (size_t) (w_r0 + 8) * RW * 4u) + w_c4_off;
            cp16_ef(&sW[stg][warp][w_r0][w_c4_off],     p0, pol);
            cp16_ef(&sW[stg][warp][w_r0 + 8][w_c4_off], p1, pol);
            if (w_c4 < 3) {
                cp16_ef(&sW[stg][warp][w_r0][16 + w_c4_off],     p0 + 16, pol);
                cp16_ef(&sW[stg][warp][w_r0 + 8][16 + w_c4_off], p1 + 16, pol);
            }
            if (lane < 16) cp4_ef(&sSeam[stg][warp][lane], bptr + (size_t) lane * RW * 4u, pol);
        }
        cp_commit();
    };

    float acc[NTILES][4];
    #pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;

    #pragma unroll
    for (int q = 0; q < STAGES - 1; ++q) issue(q, ks_beg + q);
    int cur = 0;
    #pragma unroll 1
    for (int ks = ks_beg; ks < ks_end; ++ks) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        issue((cur == 0) ? (STAGES - 1) : (cur - 1), ks + STAGES - 1);
        if (ok) {
            const uint32_t * rw0 = sW[cur][warp][gid], * rw1 = sW[cur][warp][gid + 8];
            const uint32_t seam0 = sSeam[cur][warp][gid], seam1 = sSeam[cur][warp][gid + 8];
            const int x_swz = (gid & 1) << 2;
            int ci[NTILES][4];
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) ci[nt][0] = ci[nt][1] = ci[nt][2] = ci[nt][3] = 0;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int c = (p << 2) | tid4, wi = (c * 7) >> 2;
                const bool use_seam = (wi == 26);
                const uint32_t a0 = rw0[wi], b0 = rw0[wi + 1], c0 = use_seam ? seam0 : rw0[wi + 2];
                const uint32_t a1 = rw1[wi], b1 = rw1[wi + 1], c1 = use_seam ? seam1 : rw1[wi + 2];
                const uint32_t u00 = shfr(a0, b0, sh_t), u10 = shfr(b0, c0, sh_t), u20 = c0 >> sh_t;
                const uint32_t u01 = shfr(a1, b1, sh_t), u11 = shfr(b1, c1, sh_t), u21 = c1 >> sh_t;
                const uint32_t qa0[4] = { dq4_35v2_fast(u00), dq4_35v2_fast(u01), dq4_35v2_fast(shfr(u00, u10, 14u)), dq4_35v2_fast(shfr(u01, u11, 14u)) };
                const uint32_t qa1[4] = { dq4_35v2_fast(shfr(u00, u10, 28u)), dq4_35v2_fast(shfr(u01, u11, 28u)), dq4_35v2_fast(shfr(u10, u20, 10u)), dq4_35v2_fast(shfr(u11, u21, 10u)) };
                const int xu = c ^ x_swz;
                #pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const uint4 qx = sXq[cur][nt * 8 + gid][xu];
                    mma_u8s8(ci[nt], qa0, qx.x, qx.y);
                    mma_u8s8(ci[nt], qa1, qx.z, qx.w);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int c0 = nt * 8 + tid4 * 2, c1 = c0 + 1;
                if (c0 < N) { const float xd = sXd[cur][c0], xs = sXs[cur][c0] * NEG_C; acc[nt][0] += fmaf((float) ci[nt][0], xd, xs); acc[nt][2] += fmaf((float) ci[nt][2], xd, xs); }
                if (c1 < N) { const float xd = sXd[cur][c1], xs = sXs[cur][c1] * NEG_C; acc[nt][1] += fmaf((float) ci[nt][1], xd, xs); acc[nt][3] += fmaf((float) ci[nt][3], xd, xs); }
            }
        }
        cur = (cur == STAGES - 1) ? 0 : (cur + 1);
    }
    cp_wait<0>();
    epi_splitk<NTILES, 4, false, true>(acc, ok ? (slab_ptr + pay_b) : nullptr, partials, locks, Y, sl, cta_m, ok, true, N, ldy, warp, gid, tid4, k_id, ksplit);
#else
    (void) W; (void) Xq; (void) Xd; (void) Xs; (void) partials; (void) locks; (void) Y; (void) M; (void) N; (void) K; (void) ldy;
#endif
}

static inline int pick_v3s_ks(enum ggml_type type, int cta_m, int n_k_units, int N) {
    const int ov = env_v3s_ks_override();
    if (ov > 0) return std::min(ov, std::max(1, n_k_units));
    if (n_k_units < 8) return 1;
    if (type == GGML_TYPE_AIT25V) {
        if (cta_m <= 72)  return 5;
        if (cta_m <= 128) return 3;
        return 1;
    }
    // AIT3V2 / AIT35V2: 64r K=512 2-stage zero-seam (exact K=39 split at ks=3)
    (void) N;
    if (cta_m <= 72)  return 4;
    if (cta_m <= 128) return 3;
    return 1;
}

} // namespace aitvl_v3s

bool ggml_cuda_aitvl_v3s_enabled() {
    return aitvl_v3s::env_v3s_enabled();
}

bool ggml_cuda_aitvl_v3s_try_mul_mat_f32(
        enum ggml_type type,
        const uint8_t * W, const float * X, float * Y,
        int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes,
        const aitvl_pc::cache_key * cache_key, cudaStream_t stream) {
    if (!aitvl_v3s::env_v3s_enabled()) return false;
    if (N < 2 || N > 16 || M <= 0 || K <= 0 || (M % 16) != 0 || (K % 256) != 0) return false;

    const int fmt_mask = aitvl_v3s::env_v3s_fmt_mask();
    int fbit = 0;
    switch (type) {
        case GGML_TYPE_AIT25V:  fbit = 2; break;
        case GGML_TYPE_AIT3V2:  fbit = 4; break;
        case GGML_TYPE_AIT35V2: fbit = 8; break;
        default: return false;
    }
    if ((fmt_mask & fbit) == 0) return false;

    const int n_slabs = (int) (M >> 4);
    const int n_h256  = (int) (K >> 8);
    const bool r512   = (K % 512 == 0);
    const int n_blk   = r512 ? (int) (K >> 9) : n_h256;

    // On smaller projections (M < 6144), the existing AIT3V2/AIT35V2 path is already faster or tied.
    if ((type == GGML_TYPE_AIT3V2 || type == GGML_TYPE_AIT35V2) && M < 6144 && aitvl_v3s::env_v3s_ks_override() == 0) {
        return false;
    }
    // On AIT35V2 N <= 4, existing path is faster in zero-overhead CUDA Graph replay.
    if (type == GGML_TYPE_AIT35V2 && N <= 4 && aitvl_v3s::env_v3s_ks_override() == 0) {
        return false;
    }

    const bool use_32r = false;
    const int cta_m_grid   = use_32r ? ((n_slabs + 1) >> 1) : ((n_slabs + 3) >> 2);
    const int rows_per_cta = use_32r ? 32 : 64;
    const int k_units      = (r512 && type != GGML_TYPE_AIT25V) ? n_blk : n_h256;

    const size_t base_xq_b = aitvl_pc::align256((size_t) N * (size_t) K);
    const size_t base_xd_b = aitvl_pc::align256((size_t) N * (size_t) n_h256 * sizeof(float));
    const size_t base_b    = base_xq_b + 2u * base_xd_b;
    if (scratch == nullptr || scratch_bytes < base_b) return false;

    uint8_t * scr_base = static_cast<uint8_t *>(scratch);
    const auto pv = aitvl_pc::acquire(cache_key, aitvl_pc::LAYOUT_NATURAL, N, K, X, stream);
    uint8_t * pb = pv.from_cache ? pv.base : scr_base;
    const size_t xq_b = pv.from_cache ? pv.xq_b : base_xq_b;
    const size_t xd_b = pv.from_cache ? pv.xd_b : base_xd_b;
    int8_t * Xq = reinterpret_cast<int8_t *>(pb);
    float  * Xd = reinterpret_cast<float  *>(pb + xq_b);
    float  * Xs = reinterpret_cast<float  *>(pb + xq_b + xd_b);
    if (!pv.hit) {
        aitvl_sk::k_prep_h256_f32_q8_1w<<<dim3((unsigned) n_h256, (unsigned) N), 32, 0, stream>>>(
            X, Xq, Xd, Xs, (int) K);
    }

    const int n_pad = (N <= 8) ? 8 : 16;
    const int target_k = aitvl_v3s::pick_v3s_ks(type, cta_m_grid, k_units, (int) N);
    float * parts = nullptr;
    uint32_t * locks = nullptr;
    int dev = 0;
    const int ks = aitvl_sk::prepare_launch_exact(
        cta_m_grid, rows_per_cta, n_pad, k_units, target_k, scr_base, scratch_bytes, base_b, stream, parts, locks, dev);
    const dim3 grid((unsigned) cta_m_grid, 1u, (unsigned) ks);

    switch (type) {
        case GGML_TYPE_AIT25V: {
            const int n_seg = ggml_ait25v_n_seg(K);
            static std::atomic<uint32_t> c512_1{0}, c256_1{0}, c512_2{0}, c256_2{0};
            if (N <= 8) {
                if (r512) {
                    aitvl_v3s::configure_carveout(aitvl_v3s::k_25v_64r_256_s2<512, 1>, 128, c512_1, stream);
                    aitvl_v3s::k_25v_64r_256_s2<512, 1><<<grid, 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy, n_seg);
                } else {
                    aitvl_v3s::configure_carveout(aitvl_v3s::k_25v_64r_256_s2<256, 1>, 128, c256_1, stream);
                    aitvl_v3s::k_25v_64r_256_s2<256, 1><<<grid, 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy, n_seg);
                }
            } else {
                if (r512) {
                    aitvl_v3s::configure_carveout(aitvl_v3s::k_25v_64r_256_s2<512, 2>, 128, c512_2, stream);
                    aitvl_v3s::k_25v_64r_256_s2<512, 2><<<grid, 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy, n_seg);
                } else {
                    aitvl_v3s::configure_carveout(aitvl_v3s::k_25v_64r_256_s2<256, 2>, 128, c256_2, stream);
                    aitvl_v3s::k_25v_64r_256_s2<256, 2><<<grid, 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy, n_seg);
                }
            }
            return true;
        }
        case GGML_TYPE_AIT3V2: {
            static std::atomic<uint32_t> c32_1{0}, c64_1{0}, c64_2{0}, cr256_1{0}, cr256_2{0};
            if (!r512) {
                if (N <= 8) {
                    aitvl_v3s::configure_carveout(aitvl_v3s::k_3v2_64r_256_s3<1>, 128, cr256_1, stream);
                    aitvl_v3s::k_3v2_64r_256_s3<1><<<grid, 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
                } else {
                    aitvl_v3s::configure_carveout(aitvl_v3s::k_3v2_64r_256_s3<2>, 128, cr256_2, stream);
                    aitvl_v3s::k_3v2_64r_256_s3<2><<<grid, 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
                }
            } else if (N <= 8) {
                aitvl_v3s::configure_carveout(aitvl_v3s::k_3v2_64r_512_s2<1>, 128, c64_1, stream);
                aitvl_v3s::k_3v2_64r_512_s2<1><<<grid, 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            } else {
                aitvl_v3s::configure_carveout(aitvl_v3s::k_3v2_64r_512_s2<2>, 128, c64_2, stream);
                aitvl_v3s::k_3v2_64r_512_s2<2><<<grid, 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            }
            return true;
        }
        case GGML_TYPE_AIT35V2: {
            static std::atomic<uint32_t> c32_1{0}, c64_1{0}, c64_2{0}, cr256_1{0}, cr256_2{0};
            if (!r512) {
                if (N <= 8) {
                    aitvl_v3s::configure_carveout(aitvl_v3s::k_35v2_64r_256_s3<1>, 128, cr256_1, stream);
                    aitvl_v3s::k_35v2_64r_256_s3<1><<<grid, 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
                } else {
                    aitvl_v3s::configure_carveout(aitvl_v3s::k_35v2_64r_256_s3<2>, 128, cr256_2, stream);
                    aitvl_v3s::k_35v2_64r_256_s3<2><<<grid, 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
                }
            } else if (N <= 8) {
                aitvl_v3s::configure_carveout(aitvl_v3s::k_35v2_64r_512_s2<1>, 128, c64_1, stream);
                aitvl_v3s::k_35v2_64r_512_s2<1><<<grid, 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            } else {
                aitvl_v3s::configure_carveout(aitvl_v3s::k_35v2_64r_512_s2<2>, 128, c64_2, stream);
                aitvl_v3s::k_35v2_64r_512_s2<2><<<grid, 128, 0, stream>>>(W, Xq, Xd, Xs, parts, locks, Y, (int) M, (int) N, (int) K, ldy);
            }
            return true;
        }
        default:
            return false;
    }
}
