// Wide verify kernels (N = 17..64) for GGML_TYPE_AIT5V_U2_512 and the per-row-count CUDA graph cache, see wide64-verify.cuh.

#include "wide64-verify.cuh"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool     ggml_cuda_wide64_verify_enabled(void) { return false; }
bool     ggml_cuda_wide64_graph_enabled(void) { return false; }
uint64_t ggml_cuda_wide64_fire_count(int) { return 0; }
uint64_t ggml_cuda_wide64_group_fire_count(int) { return 0; }
uint64_t ggml_cuda_wide64_glu_fire_count(int) { return 0; }
void     ggml_cuda_wide64_reset_fire_count(void) {}
void     ggml_cuda_wide64_graph_stats(struct ggml_cuda_wide64_graph_stats_t * out) {
    if (out) {
        *out = {};
    }
}
void     ggml_cuda_wide64_graph_clear(void) {}

void ggml_cuda_wide64_ait5v_mul_mat_raw(const uint8_t *, const int8_t *, const float *, const float *, float *, int64_t, int64_t,
        int64_t, int64_t, int, cudaStream_t) {
    GGML_ABORT("GGML_TYPE_AIT5V_U2_512 CUDA kernels require NVIDIA SM >= 8.0");
}

bool ggml_cuda_wide64_ait5v_verify_try(const uint8_t *, const int8_t *, const float *, const float *, float *, int64_t, int64_t,
        int64_t, int64_t, int, int, cudaStream_t) {
    return false;
}

void ggml_cuda_wide64_ait5v_group_raw(const uint8_t * const *, float * const *, const int64_t *, const int64_t *, int, int64_t,
        int64_t, const int8_t *, const float *, const float *, cudaStream_t) {
    GGML_ABORT("GGML_TYPE_AIT5V_U2_512 CUDA kernels require NVIDIA SM >= 8.0");
}

bool ggml_cuda_wide64_ait5v_group_try(const uint8_t * const *, float * const *, const int64_t *, const int64_t *, int, int64_t,
        int64_t, const int8_t *, const float *, const float *, int, cudaStream_t) {
    return false;
}

void ggml_cuda_wide64_ait5v_glu_raw(const uint8_t *, const uint8_t *, float *, int64_t, int64_t, int64_t, int64_t,
        const int8_t *, const float *, const float *, int, float, float, cudaStream_t) {
    GGML_ABORT("GGML_TYPE_AIT5V_U2_512 CUDA kernels require NVIDIA SM >= 8.0");
}

bool ggml_cuda_wide64_ait5v_glu_try(const uint8_t *, const uint8_t *, float *, int64_t, int64_t, int64_t, int64_t,
        const int8_t *, const float *, const float *, int, float, float, int, cudaStream_t) {
    return false;
}

#else // NVIDIA CUDA

#include "ait5v-kern.cuh"
#if !defined(GGML_WIDE64_STANDALONE)
#include "ait5v.cuh"
#include "unary.cuh"
#endif

#define WIDE64_CUDA_CHECK(x)                                                                                    \
    do {                                                                                                        \
        const cudaError_t err_ = (x);                                                                           \
        if (err_ != cudaSuccess) {                                                                              \
            std::fprintf(stderr, "wide64: %s failed: %s (%s:%d)\n", #x, cudaGetErrorString(err_), __FILE__, __LINE__); \
            std::abort();                                                                                       \
        }                                                                                                       \
    } while (0)

#define WIDE64_REQUIRE(cond)                                                                    \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "wide64: requirement failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); \
            std::abort();                                                                       \
        }                                                                                       \
    } while (0)

namespace wide64_kern {

using namespace ait5v_kern;

// NT n8 tiles per token group, NH token groups of 4 warps that share one staged weight block
template <int NT, int NH>
struct wide_cfg {
    static constexpr int THREADS  = 128 * NH;
    static constexpr int MIN_CTAS = NH == 2 ? 2 : NT == 1 ? 6 : NT == 2 ? 5 : 4;
    static constexpr int RING_B   = 2 * BLK_B;
    static constexpr int RED_B    = NH * 3 * NT * 128 * (int) sizeof(float); // partials of K-warps 1..3 per group
    static constexpr int SMEM_B   = RING_B > RED_B ? RING_B : RED_B;
};

// One CTA per 16-row slab. Warp w: K role w & 3 (H256 (w & 3) >> 1, groups 0..3 or 4..7 of it, exactly as the warps of
// k_ait5v_verify_imma), tokens (w >> 2) * NT * 8 + 0 .. NT * 8 - 1.
template <int NT, int NH, bool USE_U8_MMA>
static __global__ void __launch_bounds__(wide_cfg<NT, NH>::THREADS, wide_cfg<NT, NH>::MIN_CTAS) k_wide64_verify(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ Xq,
        const float   * __restrict__ Xd,
        const float   * __restrict__ Xs,
        float         * __restrict__ Y,
        int64_t ldy,
        int M,
        int N,
        int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(NT >= 1 && NT <= 4 && (NH == 1 || NH == 2), "1..4 n8 tiles, 1 or 2 token groups");
    using cfg = wide_cfg<NT, NH>;

    const int slab = blockIdx.x;
    if (slab * 16 >= M) {
        return;
    }

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int kw       = warp & 3;
    const int nh       = warp >> 2;
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int n_blk    = K >> 9;
    const int n_h256   = K >> 8;
    const int col_base = nh * (NT * 8);
    const uint8_t * slab_ptr = W + (int64_t) slab * n_blk * BLK_B;

    // double-buffered raw block ring, reused for the cross-warp reduction at the end
    __shared__ __align__(16) uint8_t s_mem[cfg::SMEM_B];

    const uint32_t k0_t   = c_k0[t];
    const uint32_t k1_t   = c_k1[t];
    const uint32_t perm_t = 0x1234u + 0x1111u * (uint32_t) t;
    constexpr float neg_c = neg_centre_eff<3, USE_U8_MMA>();
    // weights are read once per step; keep the activations (re-read by every slab) in L2 instead
    const uint64_t pol = l2_evict_first_pol();

    auto stage = [&](int buf, int blk) {
        const uint32_t  sm  = (uint32_t) __cvta_generic_to_shared(s_mem + buf * BLK_B);
        const uint8_t * src = slab_ptr + (int64_t) blk * BLK_B;
        for (int i = tid; i < BLK_B / 16; i += cfg::THREADS) {
            cp_async_cg16_ef(sm + (uint32_t) (i * 16), src + i * 16, pol);
        }
    };

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int h256   = kw >> 1;
    const int sub    = kw & 1;
    const int g_base = h256 * 8 + sub * 4;

    int buf = 0;
    if (n_blk > 0) {
        stage(0, 0);
        cp_async_commit();
    }

    for (int blk = 0; blk < n_blk; ++blk) {
        cp_async_wait<0>();
        __syncthreads();
        if (blk + 1 < n_blk) {
            stage(buf ^ 1, blk + 1);
            cp_async_commit();
        }

        const uint8_t  * cur = s_mem + buf * BLK_B;
        const __half   * sd  = reinterpret_cast<const __half *>(cur + SC_OFF);
        const uint32_t * cw0 = reinterpret_cast<const uint32_t *>(cur + CW_OFF) + g * 32;
        const uint32_t * cw1 = cw0 + 8 * 32;
        const uint32_t * fw0 = reinterpret_cast<const uint32_t *>(cur + FW_OFF) + g * 48;
        const uint32_t * fw1 = fw0 + 8 * 48;

        const float d_lo = __half2float(sd[g]);
        const float d_hi = __half2float(sd[g + 8]);

        uint32_t wp0 = cw0[(g_base * 2 - 1) & 31];
        uint32_t wp1 = cw1[(g_base * 2 - 1) & 31];

        // 4 MMAs = 128 products per H256 quarter, |sum| <= 2^22: the float-bias I2F below is exact
        int c_int[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            c_int[nt][0] = 0x4B400000; c_int[nt][1] = 0x4B400000; c_int[nt][2] = 0x4B400000; c_int[nt][3] = 0x4B400000;
        }

#pragma unroll 2
        for (int j_loc = 0; j_loc < 4; ++j_loc) {
            const int grp = g_base + j_loc;
            const uint32_t w0_a = cw0[grp * 2 + 0], w0_b = cw0[grp * 2 + 1];
            const uint32_t w1_a = cw1[grp * 2 + 0], w1_b = cw1[grp * 2 + 1];
            uint32_t f0_lo, f0_hi, f1_lo, f1_hi;
            unpack_fine_pair_sh3(fw0[grp * 3 + 0], fw0[grp * 3 + 1], fw0[grp * 3 + 2], t, f0_lo, f0_hi);
            unpack_fine_pair_sh3(fw1[grp * 3 + 0], fw1[grp * 3 + 1], fw1[grp * 3 + 2], t, f1_lo, f1_hi);

            uint32_t a[4];
            a[0] = decode_q4<3, USE_U8_MMA>(wp0,  w0_a, perm_t, k0_t, k1_t, f0_lo);
            a[1] = decode_q4<3, USE_U8_MMA>(wp1,  w1_a, perm_t, k0_t, k1_t, f1_lo);
            a[2] = decode_q4<3, USE_U8_MMA>(w0_a, w0_b, perm_t, k0_t, k1_t, f0_hi);
            a[3] = decode_q4<3, USE_U8_MMA>(w1_a, w1_b, perm_t, k0_t, k1_t, f1_hi);
            wp0 = w0_b;
            wp1 = w1_b;

            const int k_off = blk * 512 + grp * 32;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                if (col_base + nt * 8 >= N) {
                    continue; // warp-uniform: the whole tile is past N and its columns are never written
                }
                const int tok = col_base + nt * 8 + g;
                uint32_t b0 = 0u, b1 = 0u;
                if (tok < N) {
                    const uint32_t * xp = reinterpret_cast<const uint32_t *>(Xq + (int64_t) tok * K + k_off);
                    b0 = __ldg(xp + t);
                    b1 = __ldg(xp + 4 + t);
                }
                mma_m16n8k32<USE_U8_MMA>(c_int[nt], a, b0, b1);
            }
        }

        const int h_idx = blk * 2 + h256;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int col0 = col_base + nt * 8 + 2 * t;
            const int col1 = col0 + 1;
            if (col0 < N) {
                const float xd0 = __ldg(Xd + (int64_t) col0 * n_h256 + h_idx);
                const float c0  = (sub == 0) ? (__ldg(Xs + (int64_t) col0 * n_h256 + h_idx) * neg_c) : 0.0f;
                acc[nt][0] = fmaf(d_lo, fmaf(__fsub_rn(__int_as_float(c_int[nt][0]), 12582912.0f), xd0, c0), acc[nt][0]);
                acc[nt][2] = fmaf(d_hi, fmaf(__fsub_rn(__int_as_float(c_int[nt][2]), 12582912.0f), xd0, c0), acc[nt][2]);
            }
            if (col1 < N) {
                const float xd1 = __ldg(Xd + (int64_t) col1 * n_h256 + h_idx);
                const float c1  = (sub == 0) ? (__ldg(Xs + (int64_t) col1 * n_h256 + h_idx) * neg_c) : 0.0f;
                acc[nt][1] = fmaf(d_lo, fmaf(__fsub_rn(__int_as_float(c_int[nt][1]), 12582912.0f), xd1, c1), acc[nt][1]);
                acc[nt][3] = fmaf(d_hi, fmaf(__fsub_rn(__int_as_float(c_int[nt][3]), 12582912.0f), xd1, c1), acc[nt][3]);
            }
        }
        buf ^= 1;
    }

    // ((w0 + w1) + w2) + w3 per token group, the order of k_ait5v_verify_imma; K-warp 0 keeps its partial in registers
    __syncthreads();
    float * s_red = reinterpret_cast<float *>(s_mem);
    constexpr int PART = NT * 128;
    if (kw != 0) {
        float * dst = s_red + (nh * 3 + kw - 1) * PART;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            *reinterpret_cast<float4 *>(dst + nt * 128 + lane * 4) = make_float4(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
        }
    }
    __syncthreads();
    if (kw == 0) {
        const float * src = s_red + nh * 3 * PART;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int base = nt * 128 + lane * 4;
            const float4 p1 = *reinterpret_cast<const float4 *>(src + base);
            const float4 p2 = *reinterpret_cast<const float4 *>(src + PART + base);
            const float4 p3 = *reinterpret_cast<const float4 *>(src + 2 * PART + base);
            const float r0 = acc[nt][0] + p1.x + p2.x + p3.x;
            const float r1 = acc[nt][1] + p1.y + p2.y + p3.y;
            const float r2 = acc[nt][2] + p1.z + p2.z + p3.z;
            const float r3 = acc[nt][3] + p1.w + p2.w + p3.w;
            const int col0 = col_base + nt * 8 + 2 * t;
            const int col1 = col0 + 1;
            if (col0 < N) {
                Y[(int64_t) col0 * ldy + slab * 16 + g]     = r0;
                Y[(int64_t) col0 * ldy + slab * 16 + g + 8] = r2;
            }
            if (col1 < N) {
                Y[(int64_t) col1 * ldy + slab * 16 + g]     = r1;
                Y[(int64_t) col1 * ldy + slab * 16 + g + 8] = r3;
            }
        }
    }
#else
    (void)W; (void)Xq; (void)Xd; (void)Xs; (void)Y; (void)ldy; (void)M; (void)N; (void)K;
#endif
}

//
// grouped MUL_MATs and fused GLU
//

constexpr int GRP_MAX = GGML_CUDA_AIT5V_GRP_MAX;

// Member i owns the CTAs [cta_end[i-1], cta_end[i]): 16-row slabs at N <= 32, 64-row tiles at N > 32 (no CTA spans two
// members). A fused GLU is one member with W[0] = gate, W[1] = up.
struct wide64_grp_args {
    const uint8_t * W[GRP_MAX];
    float         * Y[GRP_MAX];
    int64_t         ldy[GRP_MAX];
    int             cta_end[GRP_MAX];
    int             n_slabs[GRP_MAX];
    int             n;
};

struct wide64_member {
    const uint8_t * W;
    float         * Y;
    int64_t         ldy;
    int             n_slabs;
    int             cta; // index within the member
};

// static indices only, so the args stay in the parameter bank
static __device__ __forceinline__ wide64_member wide64_grp_find(const wide64_grp_args & a, int cta_g) {
    wide64_member r;
    r.W       = a.W[0];
    r.Y       = a.Y[0];
    r.ldy     = a.ldy[0];
    r.n_slabs = a.n_slabs[0];
    r.cta     = cta_g;
#pragma unroll
    for (int i = 1; i < GRP_MAX; ++i) {
        if (i < a.n && cta_g >= a.cta_end[i - 1]) {
            r.W       = a.W[i];
            r.Y       = a.Y[i];
            r.ldy     = a.ldy[i];
            r.n_slabs = a.n_slabs[i];
            r.cta     = cta_g - a.cta_end[i - 1];
        }
    }
    return r;
}

#if defined(GGML_WIDE64_STANDALONE)
// copies of the unary.cuh functions
static __device__ __forceinline__ float ggml_cuda_op_silu_single(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float ggml_cuda_op_gelu_single(float x) {
    const float GELU_COEF_A    = 0.044715f;
    const float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;

    return 0.5f * x * (1.0f + tanhf(SQRT_2_OVER_PI * x * (1.0f + GELU_COEF_A * x * x)));
}

static __device__ __forceinline__ float ggml_cuda_op_swiglu_oai_single(float x, float g, float alpha, float limit) {
    x = fminf(x, limit);
    g = fmaxf(fminf(g, limit), -limit);

    float out_glu = x / (1.0f + expf(-x * alpha));
    out_glu = out_glu * (1.0f + g);
    return out_glu;
}

static __device__ __forceinline__ float ggml_cuda_op_swiglu_clamp_single(float gate, float up, float limit) {
    gate = fminf(gate, limit);
    up = fmaxf(fminf(up, limit), -limit);

    return ggml_cuda_op_silu_single(gate) * up;
}
#endif

// glu_eval of ait5v-glu.cu
static __device__ __forceinline__ float glu_eval(int op, float gate, float up, float alpha, float limit) {
    switch (op) {
        case GGML_CUDA_AIT5V_GLU_SWIGLU:     return ggml_cuda_op_silu_single(gate) * up;
        case GGML_CUDA_AIT5V_GLU_GEGLU:      return ggml_cuda_op_gelu_single(gate) * up;
        case GGML_CUDA_AIT5V_GLU_SWIGLU_OAI: return ggml_cuda_op_swiglu_oai_single(gate, up, alpha, limit);
        default:                             return ggml_cuda_op_swiglu_clamp_single(gate, up, limit);
    }
}

template <int NT, bool GLU>
struct multi_cfg {
    static constexpr int NM       = GLU ? 2 : 1;
    static constexpr int MIN_CTAS = GLU ? (NT == 4 ? 3 : 4) : NT == 1 ? 6 : NT == 2 ? 5 : 4;
    static constexpr int RING_B   = 2 * BLK_B;
    static constexpr int RED_B    = NM * 3 * NT * 128 * (int) sizeof(float); // partials of K-warps 1..3 per matrix
    static constexpr int SMEM_B   = RING_B > RED_B ? RING_B : RED_B;
};

// k_wide64_verify<NT, 1, true> for a group (one slab of the member that owns CTA blockIdx.x) or a fused GLU (slab
// blockIdx.x of gate and up). The GLU runs gate block 0, up block 0, gate block 1, ... through the 2-slot ring: gate always
// sits in slot 0 and up in slot 1, and one set of integer accumulators serves both.
template <int NT, bool GLU>
static __global__ void __launch_bounds__(128, multi_cfg<NT, GLU>::MIN_CTAS) k_wide64_multi(
        const wide64_grp_args args,
        const int8_t * __restrict__ Xq, const float * __restrict__ Xd, const float * __restrict__ Xs,
        int N, int K, int glu_op, float alpha, float limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(NT >= 1 && NT <= 4, "1..4 n8 tiles");
    using cfg = multi_cfg<NT, GLU>;
    constexpr int NM = cfg::NM;

    const uint8_t * Wm[NM];
    float * Y;
    int64_t ldy;
    int slab;
    if constexpr (GLU) {
        Wm[0] = args.W[0];
        Wm[1] = args.W[1];
        Y     = args.Y[0];
        ldy   = args.ldy[0];
        slab  = blockIdx.x;
    } else {
        const wide64_member mb = wide64_grp_find(args, blockIdx.x);
        Wm[0] = mb.W;
        Y     = mb.Y;
        ldy   = mb.ldy;
        slab  = mb.cta;
    }

    const int tid    = threadIdx.x;
    const int kw     = tid >> 5;
    const int lane   = tid & 31;
    const int g      = lane >> 2;
    const int t      = lane & 3;
    const int n_blk  = K >> 9;
    const int n_h256 = K >> 8;
    const int64_t slab_off = (int64_t) slab * n_blk * BLK_B;

    __shared__ __align__(16) uint8_t s_mem[cfg::SMEM_B];

    const uint32_t k0_t   = c_k0[t];
    const uint32_t k1_t   = c_k1[t];
    const uint32_t perm_t = 0x1234u + 0x1111u * (uint32_t) t;
    constexpr float neg_c = neg_centre_eff<3, true>();
    const uint64_t pol = l2_evict_first_pol();

    auto stage = [&](int buf, const uint8_t * W, int blk) {
        const uint32_t  sm  = (uint32_t) __cvta_generic_to_shared(s_mem + buf * BLK_B);
        const uint8_t * src = W + slab_off + (int64_t) blk * BLK_B;
        for (int i = tid; i < BLK_B / 16; i += 128) {
            cp_async_cg16_ef(sm + (uint32_t) (i * 16), src + i * 16, pol);
        }
    };

    float acc[NM][NT][4];
#pragma unroll
    for (int m = 0; m < NM; ++m) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            acc[m][nt][0] = 0.0f; acc[m][nt][1] = 0.0f; acc[m][nt][2] = 0.0f; acc[m][nt][3] = 0.0f;
        }
    }

    const int h256   = kw >> 1;
    const int sub    = kw & 1;
    const int g_base = h256 * 8 + sub * 4;

    if (n_blk > 0) {
        stage(0, Wm[0], 0);
        cp_async_commit();
    }

    for (int blk = 0; blk < n_blk; ++blk) {
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            const int buf = GLU ? m : (blk & 1);
            cp_async_wait<0>();
            __syncthreads();
            // the block after this one: up of the same blk behind gate, else matrix 0 of blk + 1
            const bool to_up    = m + 1 < NM;
            const int  next_blk = to_up ? blk : blk + 1;
            if (next_blk < n_blk) {
                stage(buf ^ 1, to_up ? Wm[NM - 1] : Wm[0], next_blk);
                cp_async_commit();
            }

            const uint8_t  * cur = s_mem + buf * BLK_B;
            const __half   * sd  = reinterpret_cast<const __half *>(cur + SC_OFF);
            const uint32_t * cw0 = reinterpret_cast<const uint32_t *>(cur + CW_OFF) + g * 32;
            const uint32_t * cw1 = cw0 + 8 * 32;
            const uint32_t * fw0 = reinterpret_cast<const uint32_t *>(cur + FW_OFF) + g * 48;
            const uint32_t * fw1 = fw0 + 8 * 48;

            uint32_t wp0 = cw0[(g_base * 2 - 1) & 31];
            uint32_t wp1 = cw1[(g_base * 2 - 1) & 31];

            // 4 MMAs = 128 products per H256 quarter, |sum| <= 2^22: the float-bias I2F below is exact
            int c_int[NT][4];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                c_int[nt][0] = 0x4B400000; c_int[nt][1] = 0x4B400000; c_int[nt][2] = 0x4B400000; c_int[nt][3] = 0x4B400000;
            }

#pragma unroll 2
            for (int j_loc = 0; j_loc < 4; ++j_loc) {
                const int grp = g_base + j_loc;
                const uint32_t w0_a = cw0[grp * 2 + 0], w0_b = cw0[grp * 2 + 1];
                const uint32_t w1_a = cw1[grp * 2 + 0], w1_b = cw1[grp * 2 + 1];
                uint32_t f0_lo, f0_hi, f1_lo, f1_hi;
                unpack_fine_pair_sh3(fw0[grp * 3 + 0], fw0[grp * 3 + 1], fw0[grp * 3 + 2], t, f0_lo, f0_hi);
                unpack_fine_pair_sh3(fw1[grp * 3 + 0], fw1[grp * 3 + 1], fw1[grp * 3 + 2], t, f1_lo, f1_hi);

                uint32_t a[4];
                a[0] = decode_q4<3, true>(wp0,  w0_a, perm_t, k0_t, k1_t, f0_lo);
                a[1] = decode_q4<3, true>(wp1,  w1_a, perm_t, k0_t, k1_t, f1_lo);
                a[2] = decode_q4<3, true>(w0_a, w0_b, perm_t, k0_t, k1_t, f0_hi);
                a[3] = decode_q4<3, true>(w1_a, w1_b, perm_t, k0_t, k1_t, f1_hi);
                wp0 = w0_b;
                wp1 = w1_b;

                // the up pass reads the same activations again (L1 / L2 hits) instead of holding them in registers
                const int k_off = blk * 512 + grp * 32;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    if (nt * 8 >= N) {
                        continue; // warp-uniform: the whole tile is past N and its columns are never written
                    }
                    const int tok = nt * 8 + g;
                    uint32_t b0 = 0u, b1 = 0u;
                    if (tok < N) {
                        const uint32_t * xp = reinterpret_cast<const uint32_t *>(Xq + (int64_t) tok * K + k_off);
                        b0 = __ldg(xp + t);
                        b1 = __ldg(xp + 4 + t);
                    }
                    mma_m16n8k32<true>(c_int[nt], a, b0, b1);
                }
            }

            const float d_lo = __half2float(sd[g]);
            const float d_hi = __half2float(sd[g + 8]);
            const int h_idx = blk * 2 + h256;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int col0 = nt * 8 + 2 * t;
                const int col1 = col0 + 1;
                if (col0 < N) {
                    const float xd0 = __ldg(Xd + (int64_t) col0 * n_h256 + h_idx);
                    const float c0  = (sub == 0) ? (__ldg(Xs + (int64_t) col0 * n_h256 + h_idx) * neg_c) : 0.0f;
                    acc[m][nt][0] = fmaf(d_lo, fmaf(__fsub_rn(__int_as_float(c_int[nt][0]), 12582912.0f), xd0, c0), acc[m][nt][0]);
                    acc[m][nt][2] = fmaf(d_hi, fmaf(__fsub_rn(__int_as_float(c_int[nt][2]), 12582912.0f), xd0, c0), acc[m][nt][2]);
                }
                if (col1 < N) {
                    const float xd1 = __ldg(Xd + (int64_t) col1 * n_h256 + h_idx);
                    const float c1  = (sub == 0) ? (__ldg(Xs + (int64_t) col1 * n_h256 + h_idx) * neg_c) : 0.0f;
                    acc[m][nt][1] = fmaf(d_lo, fmaf(__fsub_rn(__int_as_float(c_int[nt][1]), 12582912.0f), xd1, c1), acc[m][nt][1]);
                    acc[m][nt][3] = fmaf(d_hi, fmaf(__fsub_rn(__int_as_float(c_int[nt][3]), 12582912.0f), xd1, c1), acc[m][nt][3]);
                }
            }
        }
    }

    // ((w0 + w1) + w2) + w3 per matrix, as in k_wide64_verify
    __syncthreads();
    float * s_red = reinterpret_cast<float *>(s_mem);
    constexpr int PART = NT * 128;
    if (kw != 0) {
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            float * dst = s_red + (m * 3 + kw - 1) * PART;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                *reinterpret_cast<float4 *>(dst + nt * 128 + lane * 4) =
                        make_float4(acc[m][nt][0], acc[m][nt][1], acc[m][nt][2], acc[m][nt][3]);
            }
        }
    }
    __syncthreads();
    if (kw == 0) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int base = nt * 128 + lane * 4;
            float r[NM][4];
#pragma unroll
            for (int m = 0; m < NM; ++m) {
                const float * src = s_red + m * 3 * PART + base;
                const float4 p1 = *reinterpret_cast<const float4 *>(src);
                const float4 p2 = *reinterpret_cast<const float4 *>(src + PART);
                const float4 p3 = *reinterpret_cast<const float4 *>(src + 2 * PART);
                r[m][0] = acc[m][nt][0] + p1.x + p2.x + p3.x;
                r[m][1] = acc[m][nt][1] + p1.y + p2.y + p3.y;
                r[m][2] = acc[m][nt][2] + p1.z + p2.z + p3.z;
                r[m][3] = acc[m][nt][3] + p1.w + p2.w + p3.w;
            }
            const int col0 = nt * 8 + 2 * t;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int col = col0 + (i & 1);
                if (col < N) {
                    const float o = GLU ? glu_eval(glu_op, r[0][i], r[NM - 1][i], alpha, limit) : r[0][i];
                    Y[(int64_t) col * ldy + slab * 16 + g + (i >> 1) * 8] = o;
                }
            }
        }
    }
#else
    (void) args; (void) Xq; (void) Xd; (void) Xs; (void) N; (void) K; (void) glu_op; (void) alpha; (void) limit;
#endif
}

// N = 33..64: 64 rows x BN = 2 * NT_W * 8 tokens
template <int NT_W>
struct tile_cfg {
    static constexpr int THREADS  = 256;
    static constexpr int MIN_CTAS = 2;
    static constexpr int BN       = 2 * NT_W * 8;
    // u32 row strides: 4-B reads by rows / tokens 0..7 x lanes 0..3 hit 32 distinct banks, 16-B chunks stay aligned
    static constexpr int A_STRIDE = 20; // 16 words = 64 weights
    static constexpr int B_STRIDE = 68; // 64 words = 256 activations
};

// Warp = wn * 4 + wm: row warp wm owns slab wm of the tile, token warp wn the tokens wn * NT_W * 8 .. + NT_W * 8 - 1; each
// warp covers all of K. Per H256 block the activations are staged once (s_B, double-buffered) and read by the 4 row warps
// for every matrix; the weights go through s_A 64 columns at a time and are read by both token warps.
// SMEM: s_A 5120 B + s_B 26112 B (NT_W = 3) / 34816 B (NT_W = 4).
template <int NT_W, bool GLU, bool USE_U8_MMA>
static __global__ void __launch_bounds__(tile_cfg<NT_W>::THREADS, tile_cfg<NT_W>::MIN_CTAS) k_wide64_bm64(
        const wide64_grp_args args,
        const int8_t * __restrict__ Xq, const float * __restrict__ Xd, const float * __restrict__ Xs,
        int N, int K, int glu_op, float alpha, float limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(NT_W == 3 || NT_W == 4, "BN 48 or 64");
    using cfg = tile_cfg<NT_W>;
    constexpr int NM = GLU ? 2 : 1;

    const uint8_t * Wm[NM];
    float * Y;
    int64_t ldy;
    int slab0, n_slabs;
    if constexpr (GLU) {
        Wm[0]   = args.W[0];
        Wm[1]   = args.W[1];
        Y       = args.Y[0];
        ldy     = args.ldy[0];
        n_slabs = args.n_slabs[0];
        slab0   = blockIdx.x * 4;
    } else {
        const wide64_member mb = wide64_grp_find(args, blockIdx.x);
        Wm[0]   = mb.W;
        Y       = mb.Y;
        ldy     = mb.ldy;
        n_slabs = mb.n_slabs;
        slab0   = mb.cta * 4;
    }

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int wm       = warp & 3;
    const int wn       = warp >> 2;
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int n_h256   = K >> 8;
    const int col_base = wn * NT_W * 8;
    const int slab     = slab0 + wm;
    const bool slab_ok = slab < n_slabs; // M % 64 != 0: the last tile has fewer than 4 slabs
    const int64_t slab_bytes = (int64_t) (K >> 9) * BLK_B;

    __shared__ __align__(16) uint32_t s_A[64][cfg::A_STRIDE];
    __shared__ __align__(16) uint32_t s_B[2][cfg::BN][cfg::B_STRIDE];

    constexpr float neg_c = neg_centre_eff<3, USE_U8_MMA>();

    // 256 activation bytes of every token: 16 chunks x BN tokens over 256 threads, zeros for tokens past N
    auto load_xq = [&](int buf, int h) {
        const int u = tid & 15;
#pragma unroll
        for (int i = 0; i < cfg::BN / 16; ++i) {
            const int  tok = i * 16 + (tid >> 4);
            const bool ok  = tok < N;
            cp_async_cg16_z((uint32_t) __cvta_generic_to_shared(&s_B[buf][tok][u * 4]),
                    Xq + (ok ? (int64_t) tok * K + (int64_t) h * 256 + u * 16 : 0), ok);
        }
    };

    // 64 rows x 16 four-weight steps (groups grp0, grp0 + 1) over 256 threads: thread -> row d_row of each slab, step d_step
    const int d_step = tid & 15;
    const int d_row  = (tid >> 4) & 15;
    const int d_m8   = d_step & 7;
    const int d_t4   = d_m8 & 3;
    const int d_hi   = d_m8 >> 2;
    auto decode_w = [&](const uint8_t * W, int blk, int grp0) {
        const int grp      = grp0 + (d_step >> 3);
        const int w_idx    = grp * 2 + d_hi;
        const uint32_t k0  = c_k0[d_t4];
        const uint32_t k1  = c_k1[d_t4];
        const uint32_t prm = 0x1234u + 0x1111u * (uint32_t) d_t4;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (slab0 + s < n_slabs) {
                const uint8_t  * bp = W + (int64_t) (slab0 + s) * slab_bytes + (int64_t) blk * BLK_B;
                const uint32_t * cw = reinterpret_cast<const uint32_t *>(bp + CW_OFF) + d_row * 32;
                const uint32_t * fw = reinterpret_cast<const uint32_t *>(bp + FW_OFF) + d_row * 48 + grp * 3;
                const uint32_t w_cur = __ldg(cw + w_idx);
                const uint32_t w_prv = __ldg(cw + ((w_idx - 1) & 31));
                const uint32_t lo_w  = __ldg(fw + d_hi);
                const uint32_t p2    = __ldg(fw + 2);
                const uint32_t f_sh3 = (((lo_w >> (d_t4 << 1)) & 0x03030303u) << 3) | (((p2 >> d_m8) & 0x01010101u) << 5);
                s_A[s * 16 + d_row][d_step] = decode_q4<3, USE_U8_MMA>(w_prv, w_cur, prm, k0, k1, f_sh3);
            }
        }
    };

    float acc[NM][NT_W][4];
#pragma unroll
    for (int m = 0; m < NM; ++m) {
#pragma unroll
        for (int nt = 0; nt < NT_W; ++nt) {
            acc[m][nt][0] = 0.0f; acc[m][nt][1] = 0.0f; acc[m][nt][2] = 0.0f; acc[m][nt][3] = 0.0f;
        }
    }

    int buf = 0;
    if (n_h256 > 0) {
        load_xq(0, 0);
        cp_async_commit();
    }

#pragma unroll 1
    for (int h = 0; h < n_h256; ++h) {
        const int  blk  = h >> 1;
        const bool more = h + 1 < n_h256;
        // the readers of slot buf ^ 1 passed the barrier that ends the previous H256 block
        if (more) {
            load_xq(buf ^ 1, h + 1);
            cp_async_commit();
        }

#pragma unroll
        for (int m = 0; m < NM; ++m) {
            // own slab's two row scales, straight from global: no shared copy that a faster warp could overwrite
            float d_lo = 0.0f, d_hi = 0.0f;
            if (slab_ok) {
                const __half * sd = reinterpret_cast<const __half *>(Wm[m] + (int64_t) slab * slab_bytes + (int64_t) blk * BLK_B + SC_OFF);
                d_lo = __half2float(__ldg(sd + g));
                d_hi = __half2float(__ldg(sd + g + 8));
            }

            // 8 MMAs = 256 products per H256 block, |sum| < 2^23: exact in FP32
            int c_int[NT_W][4];
#pragma unroll
            for (int nt = 0; nt < NT_W; ++nt) {
                c_int[nt][0] = 0; c_int[nt][1] = 0; c_int[nt][2] = 0; c_int[nt][3] = 0;
            }

#pragma unroll 1
            for (int ck = 0; ck < 4; ++ck) {
                decode_w(Wm[m], blk, (h & 1) * 8 + ck * 2);
                if (m == 0 && ck == 0) {
                    // the current H256 block has landed; the next one may still be in flight
                    if (more) {
                        cp_async_wait<1>();
                    } else {
                        cp_async_wait<0>();
                    }
                }
                __syncthreads();

#pragma unroll
                for (int k32 = 0; k32 < 2; ++k32) {
                    const int ka = k32 * 8 + t;
                    const int kb = ck * 16 + ka;
                    uint32_t a[4];
                    a[0] = s_A[wm * 16 + g][ka];
                    a[1] = s_A[wm * 16 + g + 8][ka];
                    a[2] = s_A[wm * 16 + g][ka + 4];
                    a[3] = s_A[wm * 16 + g + 8][ka + 4];
#pragma unroll
                    for (int nt = 0; nt < NT_W; ++nt) {
                        if (col_base + nt * 8 >= N) {
                            continue; // warp-uniform: the whole tile is past N and its columns are never written
                        }
                        const int tok = col_base + nt * 8 + g;
                        mma_m16n8k32<USE_U8_MMA>(c_int[nt], a, s_B[buf][tok][kb], s_B[buf][tok][kb + 4]);
                    }
                }
                __syncthreads(); // s_A is rewritten next, and s_B[buf] after the last ck
            }

#pragma unroll
            for (int nt = 0; nt < NT_W; ++nt) {
                const int col0 = col_base + nt * 8 + 2 * t;
                const int col1 = col0 + 1;
                if (col0 < N) {
                    const float xd0 = __ldg(Xd + (int64_t) col0 * n_h256 + h);
                    const float xs0 = __ldg(Xs + (int64_t) col0 * n_h256 + h) * neg_c;
                    acc[m][nt][0] = fmaf(d_lo, fmaf((float) c_int[nt][0], xd0, xs0), acc[m][nt][0]);
                    acc[m][nt][2] = fmaf(d_hi, fmaf((float) c_int[nt][2], xd0, xs0), acc[m][nt][2]);
                }
                if (col1 < N) {
                    const float xd1 = __ldg(Xd + (int64_t) col1 * n_h256 + h);
                    const float xs1 = __ldg(Xs + (int64_t) col1 * n_h256 + h) * neg_c;
                    acc[m][nt][1] = fmaf(d_lo, fmaf((float) c_int[nt][1], xd1, xs1), acc[m][nt][1]);
                    acc[m][nt][3] = fmaf(d_hi, fmaf((float) c_int[nt][3], xd1, xs1), acc[m][nt][3]);
                }
            }
        }
        buf ^= 1;
    }

    if (slab_ok) {
#pragma unroll
        for (int nt = 0; nt < NT_W; ++nt) {
            const int col0 = col_base + nt * 8 + 2 * t;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int col = col0 + (i & 1);
                if (col < N) {
                    const float o = GLU ? glu_eval(glu_op, acc[0][nt][i], acc[NM - 1][nt][i], alpha, limit) : acc[0][nt][i];
                    Y[(int64_t) col * ldy + slab * 16 + g + (i >> 1) * 8] = o;
                }
            }
        }
    }
#else
    (void) args; (void) Xq; (void) Xd; (void) Xs; (void) N; (void) K; (void) glu_op; (void) alpha; (void) limit;
#endif
}

struct launch_args {
    const uint8_t * W;
    const int8_t  * Xq;
    const float   * Xd;
    const float   * Xs;
    float         * Y;
    int64_t M, N, K, ldy;
    cudaStream_t stream;
};

template <int NT, int NH, bool USE_U8_MMA>
static void launch_one(const launch_args & a, bool prepare_only) {
    using cfg = wide_cfg<NT, NH>;
    static std::atomic<uint32_t> carveout_done{0};
    set_l1_preserving_carveout(k_wide64_verify<NT, NH, USE_U8_MMA>, cfg::THREADS, carveout_done);
    if (prepare_only) {
        return;
    }
    k_wide64_verify<NT, NH, USE_U8_MMA><<<(unsigned) (a.M / 16), cfg::THREADS, 0, a.stream>>>(
        a.W, a.Xq, a.Xd, a.Xs, a.Y, a.ldy, (int) a.M, (int) a.N, (int) a.K);
}

template <int NT, int NH>
static void launch_shape(const launch_args & a, int mode, bool prepare_only) {
    if (mode == 0) {
        launch_one<NT, NH, true>(a, prepare_only);
    } else {
        launch_one<NT, NH, false>(a, prepare_only);
    }
}

// a group (glu = false, n members) or a fused GLU (glu = true, n = 1, W[0] = gate, W[1] = up)
struct wide_job {
    const uint8_t * W[GRP_MAX];
    float         * Y[GRP_MAX];
    int64_t         ldy[GRP_MAX];
    int64_t         M[GRP_MAX];
    int             n;
    bool            glu;
    int             glu_op;
    float           alpha;
    float           limit;
    const int8_t  * Xq;
    const float   * Xd;
    const float   * Xs;
    int64_t         N, K;
    cudaStream_t    stream;
};

static bool job_ok(const wide_job & j) {
    if (j.n < 1 || j.n > (j.glu ? 1 : GRP_MAX) || j.N < 1 || j.N > 64 || j.K <= 0 || (j.K % 512) != 0 || j.K > INT_MAX ||
            (reinterpret_cast<uintptr_t>(j.Xq) & 15u) != 0u) {
        return false;
    }
    if (j.glu && (j.glu_op < GGML_CUDA_AIT5V_GLU_SWIGLU || j.glu_op > GGML_CUDA_AIT5V_GLU_SWIGLU_CLAMP ||
            (reinterpret_cast<uintptr_t>(j.W[1]) & 15u) != 0u)) {
        return false;
    }
    int64_t rows = 0;
    for (int i = 0; i < j.n; ++i) {
        if (j.M[i] <= 0 || (j.M[i] % 16) != 0 || j.M[i] > INT_MAX || j.ldy[i] < j.M[i] ||
                (reinterpret_cast<uintptr_t>(j.W[i]) & 15u) != 0u) {
            return false;
        }
        rows += j.M[i];
    }
    return rows <= INT_MAX;
}

// returns the number of CTAs
static int job_args(const wide_job & j, int rows_per_cta, wide64_grp_args & a) {
    a = {};
    int ctas = 0;
    for (int i = 0; i < j.n; ++i) {
        ctas += (int) ((j.M[i] + rows_per_cta - 1) / rows_per_cta);
        a.W[i]       = j.W[i];
        a.Y[i]       = j.Y[i];
        a.ldy[i]     = j.ldy[i];
        a.cta_end[i] = ctas;
        a.n_slabs[i] = (int) (j.M[i] / 16);
    }
    if (j.glu) {
        a.W[1] = j.W[1];
    }
    a.n = j.n;
    return ctas;
}

template <int NT, bool GLU>
static void launch_multi(const wide_job & j, bool prepare_only) {
    static std::atomic<uint32_t> carveout_done{0};
    set_l1_preserving_carveout(k_wide64_multi<NT, GLU>, 128, carveout_done);
    if (prepare_only) {
        return;
    }
    wide64_grp_args a;
    const int ctas = job_args(j, 16, a);
    k_wide64_multi<NT, GLU><<<ctas, 128, 0, j.stream>>>(
        a, j.Xq, j.Xd, j.Xs, (int) j.N, (int) j.K, j.glu_op, j.alpha, j.limit);
}

template <int NT_W, bool GLU, bool USE_U8_MMA>
static void launch_bm64(const wide_job & j, bool prepare_only) {
    static std::atomic<uint32_t> carveout_done{0};
    set_l1_preserving_carveout(k_wide64_bm64<NT_W, GLU, USE_U8_MMA>, tile_cfg<NT_W>::THREADS, carveout_done);
    if (prepare_only) {
        return;
    }
    wide64_grp_args a;
    const int ctas = job_args(j, 64, a);
    k_wide64_bm64<NT_W, GLU, USE_U8_MMA><<<ctas, tile_cfg<NT_W>::THREADS, 0, j.stream>>>(
        a, j.Xq, j.Xd, j.Xs, (int) j.N, (int) j.K, j.glu_op, j.alpha, j.limit);
}

template <bool GLU>
static void launch_job_t(const wide_job & j, bool prepare_only) {
#if defined(GGML_WIDE64_STANDALONE)
    if (j.N <= 8) {
        launch_multi<1, GLU>(j, prepare_only);
        return;
    }
    if (j.N <= 16) {
        launch_multi<2, GLU>(j, prepare_only);
        return;
    }
#endif
    if (j.N <= 24) {
        launch_multi<3, GLU>(j, prepare_only);
    } else if (j.N <= 32) {
        launch_multi<4, GLU>(j, prepare_only);
    } else if (j.N <= 48) {
        launch_bm64<3, GLU, true>(j, prepare_only);
    } else {
        launch_bm64<4, GLU, true>(j, prepare_only);
    }
}

// prepare_only: set the kernel attributes outside of any stream capture
static void launch_job(const wide_job & j, bool prepare_only) {
    if (j.glu) {
        launch_job_t<true>(j, prepare_only);
    } else {
        launch_job_t<false>(j, prepare_only);
    }
}

// single MUL_MAT; prepare_only as above
static void launch_wide(const launch_args & a, int mode, bool prepare_only) {
#if defined(GGML_WIDE64_STANDALONE)
    if (a.N <= 8) {
        launch_shape<1, 1>(a, mode, prepare_only);
        return;
    }
    if (a.N <= 16) {
        launch_shape<2, 1>(a, mode, prepare_only);
        return;
    }
#endif
    if (a.N <= 24) {
        launch_shape<3, 1>(a, mode, prepare_only);
        return;
    }
    if (a.N <= 32) {
        launch_shape<4, 1>(a, mode, prepare_only);
        return;
    }
    wide_job j = {};
    j.n      = 1;
    j.W[0]   = a.W;
    j.Y[0]   = a.Y;
    j.ldy[0] = a.ldy;
    j.M[0]   = a.M;
    j.Xq     = a.Xq;
    j.Xd     = a.Xd;
    j.Xs     = a.Xs;
    j.N      = a.N;
    j.K      = a.K;
    j.stream = a.stream;
    if (a.N <= 48) {
        if (mode == 0) {
            launch_bm64<3, false, true>(j, prepare_only);
        } else {
            launch_bm64<3, false, false>(j, prepare_only);
        }
    } else {
        if (mode == 0) {
            launch_bm64<4, false, true>(j, prepare_only);
        } else {
            launch_bm64<4, false, false>(j, prepare_only);
        }
    }
}

static uint64_t mix64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27; x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

// graph cache tag: every value baked into the launch (N is the row part of the cache key)
static uint64_t job_tag(const wide_job & j) {
    uint64_t tag = j.glu ? 2u : 1u;
    auto add = [&](uint64_t v) { tag = mix64((tag ^ v) + 0x9e3779b97f4a7c15ull); };
    add((uint64_t) j.n);
    for (int i = 0; i < j.n; ++i) {
        add(reinterpret_cast<uintptr_t>(j.W[i]));
        add(reinterpret_cast<uintptr_t>(j.Y[i]));
        add((uint64_t) j.ldy[i]);
        add((uint64_t) j.M[i]);
    }
    add(reinterpret_cast<uintptr_t>(j.Xq));
    add(reinterpret_cast<uintptr_t>(j.Xd));
    add(reinterpret_cast<uintptr_t>(j.Xs));
    add((uint64_t) j.K);
    if (j.glu) {
        uint32_t f[2];
        std::memcpy(&f[0], &j.alpha, 4);
        std::memcpy(&f[1], &j.limit, 4);
        add(reinterpret_cast<uintptr_t>(j.W[1]));
        add((uint64_t) j.glu_op);
        add(((uint64_t) f[0] << 32) | f[1]);
    }
    return tag;
}

enum fire_kind { FIRE_DENSE = 0, FIRE_GROUP = 1, FIRE_GLU = 2 };

static std::atomic<uint64_t> g_fire[3][65];

static void count_fire(fire_kind kind, int64_t N) {
    if (N >= 1 && N <= 64) {
        const uint64_t prev = g_fire[kind][N].fetch_add(1, std::memory_order_relaxed);
        if (prev == 0) {
            static const bool log_on = [] {
                const char * e = std::getenv("GGML_CUDA_WIDE64_LOG");
                return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
            }();
            if (log_on) {
                static const char * const names[3] = { "dense", "group", "glu" };
                std::fprintf(stderr, "[WIDE64_FIRE] kind=%s N=%lld tile=%s\n",
                        names[kind], (long long) N, (N > 32 ? "bm64" : "slab16"));
            }
        }
    }
}

static uint64_t fire_count(fire_kind kind, int n) {
    if (n > 64) {
        return 0;
    }
    if (n >= 1) {
        return g_fire[kind][n].load(std::memory_order_relaxed);
    }
    uint64_t s = 0;
    for (int i = 1; i <= 64; ++i) {
        s += g_fire[kind][i].load(std::memory_order_relaxed);
    }
    return s;
}

static bool env_flag(const char * name, bool def) {
    const char * e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') {
        return def;
    }
    return std::atoi(e) != 0;
}

static bool device_is_ampere_plus(int device) {
    static std::atomic<int8_t> known[64];
    if (device >= 0 && device < 64) {
        const int8_t v = known[device].load(std::memory_order_relaxed);
        if (v != 0) {
            return v > 0;
        }
    }
    int major = 0;
    const bool ok = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess && major >= 8;
    if (device >= 0 && device < 64) {
        known[device].store(ok ? 1 : -1, std::memory_order_relaxed);
    }
    return ok;
}

// the cache of the *_try entries; never destroyed, so no graph is torn down after the CUDA runtime unloads at exit.
// 512: a 52-layer model has ~200 distinct launches per row count
static wide64_graph_cache & global_cache() {
    static wide64_graph_cache * c = new wide64_graph_cache(1, 512);
    return *c;
}

// launches the job (graph replay when enabled); false when it does not fit
static bool try_job(const wide_job & j, fire_kind kind, int device) {
    if (!ggml_cuda_wide64_verify_enabled() || j.N < 17 || j.N > 64 || !job_ok(j) || !device_is_ampere_plus(device)) {
        return false;
    }
    launch_job(j, true);
    if (ggml_cuda_wide64_graph_enabled()) {
        WIDE64_CUDA_CHECK(global_cache().replay_or_capture(device, j.stream, job_tag(j), (int32_t) j.N,
                [&]() { launch_job(j, false); }));
    } else {
        launch_job(j, false);
        WIDE64_CUDA_CHECK(cudaGetLastError());
    }
    count_fire(kind, j.N);
    return true;
}

} // namespace wide64_kern

//
// graph cache
//

size_t wide64_graph_cache::key_hash::operator()(const key_t & k) const {
    uint64_t h = wide64_kern::mix64(k.tag ^ 0x9e3779b97f4a7c15ull);
    h = wide64_kern::mix64(h ^ (uint64_t) reinterpret_cast<uintptr_t>(k.stream));
    h = wide64_kern::mix64(h ^ (((uint64_t) (uint32_t) k.device << 32) | (uint32_t) k.row_bucket));
    return (size_t) h;
}

wide64_graph_cache::wide64_graph_cache(int32_t row_step_, size_t max_graphs_)
    : row_step(std::max(1, row_step_)), max_graphs(std::max<size_t>(1, max_graphs_)) {}

wide64_graph_cache::~wide64_graph_cache() {
    clear();
}

void wide64_graph_cache::set_enabled(bool v) {
    std::lock_guard<std::mutex> lk(mtx);
    on = v;
}

bool wide64_graph_cache::enabled() const {
    std::lock_guard<std::mutex> lk(mtx);
    return on;
}

void wide64_graph_cache::evict_lru_locked() {
    auto lru = graphs.end();
    for (auto it = graphs.begin(); it != graphs.end(); ++it) {
        if (lru == graphs.end() || it->second.last_use < lru->second.last_use) {
            lru = it;
        }
    }
    if (lru != graphs.end()) {
        (void) cudaGraphExecDestroy(lru->second.exec);
        graphs.erase(lru);
        st.evictions++;
    }
}

cudaError_t wide64_graph_cache::replay_or_capture(int device, cudaStream_t stream, uint64_t tag, int32_t rows,
        const std::function<void()> & launch) {
    auto direct = [&]() {
        launch();
        return cudaGetLastError();
    };

    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    bool capturing = false;
    if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess) {
        (void) cudaGetLastError();
        capturing = true; // cannot tell: do not nest a capture
    } else {
        capturing = cs != cudaStreamCaptureStatusNone;
    }

    const key_t key = { device, stream, tag, (std::max(rows, 0) + row_step - 1) / row_step };
    {
        std::lock_guard<std::mutex> lk(mtx);
        if (!on || capturing) {
            st.direct++;
        } else {
            auto it = graphs.find(key);
            if (it != graphs.end()) {
                it->second.last_use = ++clock;
                st.hits++;
                // under the lock: an eviction by another thread cannot destroy the exec while it is being launched
                return cudaGraphLaunch(it->second.exec, stream);
            }
        }
    }
    if (!on || capturing) {
        return direct();
    }

    // miss: capture outside the lock (other streams may replay meanwhile); the kernels run when the graph is launched
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (err == cudaSuccess) {
        launch();
        const cudaError_t err_launch = cudaGetLastError();
        err = cudaStreamEndCapture(stream, &graph);
        if (err == cudaSuccess && err_launch != cudaSuccess) {
            err = err_launch;
        }
    }
    cudaGraphExec_t exec = nullptr;
    if (err == cudaSuccess && graph != nullptr) {
        err = cudaGraphInstantiateWithFlags(&exec, graph, 0);
    }
    if (graph != nullptr) {
        (void) cudaGraphDestroy(graph);
    }
    if (err != cudaSuccess || exec == nullptr) {
        // e.g. cudaErrorMemoryAllocation from the instantiate: run eagerly now, try to capture again next time
        (void) cudaGetLastError();
        if (exec != nullptr) {
            (void) cudaGraphExecDestroy(exec);
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            st.fallbacks++;
        }
        return direct();
    }

    err = cudaGraphLaunch(exec, stream);
    std::lock_guard<std::mutex> lk(mtx);
    st.captures++;
    if (graphs.find(key) != graphs.end()) {
        // another thread stored this key meanwhile; an in-flight exec is freed when its launch completes
        (void) cudaGraphExecDestroy(exec);
    } else {
        if (graphs.size() >= max_graphs) {
            evict_lru_locked();
        }
        graphs.emplace(key, entry_t{ exec, ++clock });
    }
    st.live_graphs = graphs.size();
    return err;
}

void wide64_graph_cache::invalidate_tag(uint64_t tag) {
    std::lock_guard<std::mutex> lk(mtx);
    for (auto it = graphs.begin(); it != graphs.end();) {
        if (it->first.tag == tag) {
            (void) cudaGraphExecDestroy(it->second.exec);
            it = graphs.erase(it);
        } else {
            ++it;
        }
    }
    st.live_graphs = graphs.size();
}

void wide64_graph_cache::clear() {
    std::lock_guard<std::mutex> lk(mtx);
    for (auto & kv : graphs) {
        (void) cudaGraphExecDestroy(kv.second.exec);
    }
    graphs.clear();
    st.live_graphs = 0;
}

wide64_graph_cache::stats_t wide64_graph_cache::stats() const {
    std::lock_guard<std::mutex> lk(mtx);
    stats_t s = st;
    s.live_graphs = graphs.size();
    return s;
}

//
// exported
//

bool ggml_cuda_wide64_verify_enabled(void) {
    // explicit GGML_CUDA_WIDE64_VERIFY wins (0 = off, nonzero = on); unset follows LLAMA_SPEC_WIDE64 (unset = off)
    static const bool v = [] {
        const char * e = std::getenv("GGML_CUDA_WIDE64_VERIFY");
        if (e != nullptr && e[0] != '\0') {
            return std::atoi(e) != 0;
        }
        return wide64_kern::env_flag("LLAMA_SPEC_WIDE64", false);
    }();
    return v;
}

bool ggml_cuda_wide64_graph_enabled(void) {
    static const bool v = wide64_kern::env_flag("GGML_CUDA_WIDE64_GRAPH", false);
    return v;
}

uint64_t ggml_cuda_wide64_fire_count(int n) {
    return wide64_kern::fire_count(wide64_kern::FIRE_DENSE, n);
}

uint64_t ggml_cuda_wide64_group_fire_count(int n) {
    return wide64_kern::fire_count(wide64_kern::FIRE_GROUP, n);
}

uint64_t ggml_cuda_wide64_glu_fire_count(int n) {
    return wide64_kern::fire_count(wide64_kern::FIRE_GLU, n);
}

void ggml_cuda_wide64_reset_fire_count(void) {
    for (auto & kind : wide64_kern::g_fire) {
        for (auto & c : kind) {
            c.store(0, std::memory_order_relaxed);
        }
    }
}

void ggml_cuda_wide64_graph_stats(struct ggml_cuda_wide64_graph_stats_t * out) {
    if (out == nullptr) {
        return;
    }
    const wide64_graph_cache::stats_t s = wide64_kern::global_cache().stats();
    out->hits        = s.hits;
    out->captures    = s.captures;
    out->fallbacks   = s.fallbacks;
    out->evictions   = s.evictions;
    out->live_graphs = s.live_graphs;
    out->direct      = s.direct;
}

void ggml_cuda_wide64_graph_clear(void) {
    wide64_kern::global_cache().clear();
}

void ggml_cuda_wide64_ait5v_mul_mat_raw(
        const uint8_t * W, const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t M, int64_t N, int64_t K, int64_t ldy,
        int mode, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) {
        return;
    }
    WIDE64_REQUIRE(N <= 64 && (M % 16) == 0 && (K % 512) == 0 && M <= INT_MAX && K <= INT_MAX && (mode == 0 || mode == 1));
    wide64_kern::count_fire(wide64_kern::FIRE_DENSE, N);
#if !defined(GGML_WIDE64_STANDALONE)
    if (N <= 16) {
        ggml_cuda_ait5v_mul_mat_raw(W, Xq, Xd, Xs, Y, M, N, K, ldy, mode, stream);
        return;
    }
#endif
    WIDE64_REQUIRE(N <= 32 || (reinterpret_cast<uintptr_t>(Xq) & 15u) == 0u);
    const wide64_kern::launch_args a = { W, Xq, Xd, Xs, Y, M, N, K, ldy, stream };
    wide64_kern::launch_wide(a, mode, false);
    WIDE64_CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_wide64_ait5v_verify_try(
        const uint8_t * W, const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t M, int64_t N, int64_t K, int64_t ldy,
        int mode, int device, cudaStream_t stream) {
    if (!ggml_cuda_wide64_verify_enabled()) {
        return false;
    }
    if (N < 17 || N > 64 || M <= 0 || (M % 16) != 0 || M > INT_MAX || K <= 0 || (K % 512) != 0 || K > INT_MAX ||
            ldy < M || (mode != 0 && mode != 1)) {
        return false;
    }
    // N > 32 copies the activations with 16-B cp.async
    if ((reinterpret_cast<uintptr_t>(W) & 15u) != 0u || (reinterpret_cast<uintptr_t>(Xq) & (N > 32 ? 15u : 3u)) != 0u) {
        return false;
    }
    if (!wide64_kern::device_is_ampere_plus(device)) {
        return false;
    }

    const wide64_kern::launch_args a = { W, Xq, Xd, Xs, Y, M, N, K, ldy, stream };
    wide64_kern::launch_wide(a, mode, true);
    if (ggml_cuda_wide64_graph_enabled()) {
        uint64_t tag = wide64_kern::mix64(reinterpret_cast<uintptr_t>(W));
        tag = wide64_kern::mix64(tag ^ reinterpret_cast<uintptr_t>(Xq));
        tag = wide64_kern::mix64(tag ^ reinterpret_cast<uintptr_t>(Xd));
        tag = wide64_kern::mix64(tag ^ reinterpret_cast<uintptr_t>(Xs));
        tag = wide64_kern::mix64(tag ^ reinterpret_cast<uintptr_t>(Y));
        tag = wide64_kern::mix64(tag ^ (uint64_t) M ^ ((uint64_t) K << 32));
        tag = wide64_kern::mix64(tag ^ (uint64_t) ldy ^ ((uint64_t) mode << 62));
        WIDE64_CUDA_CHECK(wide64_kern::global_cache().replay_or_capture(device, stream, tag, (int32_t) N,
                [&]() { wide64_kern::launch_wide(a, mode, false); }));
    } else {
        wide64_kern::launch_wide(a, mode, false);
        WIDE64_CUDA_CHECK(cudaGetLastError());
    }
    wide64_kern::count_fire(wide64_kern::FIRE_DENSE, N);
    return true;
}

static wide64_kern::wide_job make_group_job(
        const uint8_t * const * W, float * const * Y, const int64_t * ldy, const int64_t * M, int n,
        int64_t N, int64_t K, const int8_t * Xq, const float * Xd, const float * Xs, cudaStream_t stream) {
    wide64_kern::wide_job j = {};
    j.n = n;
    for (int i = 0; i < n && i < wide64_kern::GRP_MAX; ++i) {
        j.W[i]   = W[i];
        j.Y[i]   = Y[i];
        j.ldy[i] = ldy[i];
        j.M[i]   = M[i];
    }
    j.Xq = Xq; j.Xd = Xd; j.Xs = Xs;
    j.N  = N;
    j.K  = K;
    j.stream = stream;
    return j;
}

static wide64_kern::wide_job make_glu_job(
        const uint8_t * Wg, const uint8_t * Wu, float * Y, int64_t ldy, int64_t M, int64_t N, int64_t K,
        const int8_t * Xq, const float * Xd, const float * Xs, int glu_op, float alpha, float limit, cudaStream_t stream) {
    wide64_kern::wide_job j = make_group_job(&Wg, &Y, &ldy, &M, 1, N, K, Xq, Xd, Xs, stream);
    j.glu    = true;
    j.W[1]   = Wu;
    j.glu_op = glu_op;
    j.alpha  = alpha;
    j.limit  = limit;
    return j;
}

void ggml_cuda_wide64_ait5v_group_raw(
        const uint8_t * const * W, float * const * Y, const int64_t * ldy, const int64_t * M, int n,
        int64_t N, int64_t K, const int8_t * Xq, const float * Xd, const float * Xs, cudaStream_t stream) {
    const wide64_kern::wide_job j = make_group_job(W, Y, ldy, M, n, N, K, Xq, Xd, Xs, stream);
    WIDE64_REQUIRE(wide64_kern::job_ok(j));
    wide64_kern::count_fire(wide64_kern::FIRE_GROUP, N);
#if !defined(GGML_WIDE64_STANDALONE)
    if (N <= 16) {
        ggml_cuda_ait5v_mm_small(W, Y, ldy, M, n, N, K, Xq, Xd, Xs, stream);
        return;
    }
#endif
    wide64_kern::launch_job(j, false);
    WIDE64_CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_wide64_ait5v_group_try(
        const uint8_t * const * W, float * const * Y, const int64_t * ldy, const int64_t * M, int n,
        int64_t N, int64_t K, const int8_t * Xq, const float * Xd, const float * Xs, int device, cudaStream_t stream) {
    if (!ggml_cuda_wide64_verify_enabled()) {
        return false;
    }
    return wide64_kern::try_job(make_group_job(W, Y, ldy, M, n, N, K, Xq, Xd, Xs, stream), wide64_kern::FIRE_GROUP, device);
}

void ggml_cuda_wide64_ait5v_glu_raw(
        const uint8_t * Wg, const uint8_t * Wu, float * Y, int64_t ldy, int64_t M, int64_t N, int64_t K,
        const int8_t * Xq, const float * Xd, const float * Xs, int glu_op, float alpha, float limit, cudaStream_t stream) {
    const wide64_kern::wide_job j = make_glu_job(Wg, Wu, Y, ldy, M, N, K, Xq, Xd, Xs, glu_op, alpha, limit, stream);
    WIDE64_REQUIRE(wide64_kern::job_ok(j));
    wide64_kern::count_fire(wide64_kern::FIRE_GLU, N);
#if !defined(GGML_WIDE64_STANDALONE)
    if (N <= 16) {
        ggml_cuda_ait5v_glu_small(Wg, Wu, Y, ldy, M, N, K, Xq, Xd, Xs, glu_op, alpha, limit, stream);
        return;
    }
#endif
    wide64_kern::launch_job(j, false);
    WIDE64_CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_wide64_ait5v_glu_try(
        const uint8_t * Wg, const uint8_t * Wu, float * Y, int64_t ldy, int64_t M, int64_t N, int64_t K,
        const int8_t * Xq, const float * Xd, const float * Xs, int glu_op, float alpha, float limit,
        int device, cudaStream_t stream) {
    if (!ggml_cuda_wide64_verify_enabled()) {
        return false;
    }
    return wide64_kern::try_job(make_glu_job(Wg, Wu, Y, ldy, M, N, K, Xq, Xd, Xs, glu_op, alpha, limit, stream),
            wide64_kern::FIRE_GLU, device);
}

#endif // NVIDIA CUDA
