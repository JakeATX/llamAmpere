// AIT5V_U2_512 grouped and fused-GLU decode / verify launches, see ait5v-glu.cuh.

#include "ait5v-glu.cuh"
#include "ait5v-igemm.cuh"
#include "aitv-igemm.cuh"
#include "ait5v.cuh"
#include "wide64-verify.cuh"
#include "unary.cuh"
#include "ggml-ait5v.h"
#include "ggml-backend-impl.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace {

bool ait5v_legacy() {
    const char * d = std::getenv("LLAMA_DEFAULTS");
    return d != nullptr && std::strcmp(d, "legacy") == 0;
}

bool ait5v_env_on(const char * name) {
    const char * v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') {
        return !ait5v_legacy();
    }
    return std::atoi(v) != 0;
}

} // namespace

bool ggml_cuda_ait5v_glu_enabled() {
    static const bool on = ait5v_env_on("GGML_CUDA_AIT5V_GLU");
    return on;
}

bool ggml_cuda_ait5v_group_enabled() {
    static const bool on = ait5v_env_on("GGML_CUDA_AIT5V_GROUP");
    return on;
}

bool ggml_cuda_ait5v_ef_enabled() {
    static const bool on = ait5v_env_on("GGML_CUDA_AIT5V_EF");
    return on;
}

int64_t ggml_cuda_ait5v_small_max_n() {
    static const int64_t max_n = ait5v_env_on("GGML_CUDA_AIT5V_V32") ? 32 : 16;
    return max_n;
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

void ggml_cuda_ait5v_mm_small(const uint8_t * const *, float * const *, const int64_t *, const int64_t *, int,
                              int64_t, int64_t, const int8_t *, const float *, const float *, cudaStream_t) {
    GGML_ABORT("GGML_TYPE_AIT5V_U2_512 CUDA kernels require NVIDIA SM >= 8.0");
}

void ggml_cuda_ait5v_glu_small(const uint8_t *, const uint8_t *, float *, int64_t, int64_t, int64_t, int64_t,
                               const int8_t *, const float *, const float *, int, float, float, cudaStream_t) {
    GGML_ABORT("GGML_TYPE_AIT5V_U2_512 CUDA kernels require NVIDIA SM >= 8.0");
}

bool ggml_cuda_ait5v_dense_glu_try(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    return false;
}

bool ggml_cuda_ait5v_group_try(ggml_backend_cuda_context &, ggml_tensor * const *, int) {
    return false;
}

#else // NVIDIA CUDA

#include "ait5v-kern.cuh"

namespace ait5v_mm {

using namespace ait5v_kern;

constexpr int GRP_MAX = GGML_CUDA_AIT5V_GRP_MAX;

// member i owns the global slabs [slab_end[i-1], slab_end[i])
struct grp_args {
    const uint8_t * W[GRP_MAX];
    float         * Y[GRP_MAX];
    int64_t         ldy[GRP_MAX];
    int             slab_end[GRP_MAX];
    int             n;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// static indices only, so the args stay in the parameter bank
static __device__ __forceinline__ void grp_find(const grp_args & a, int slab_g, const uint8_t * & W, float * & Y,
                                                int64_t & ldy, int & slab) {
    W   = a.W[0];
    Y   = a.Y[0];
    ldy = a.ldy[0];
    int base = 0;
#pragma unroll
    for (int i = 1; i < GRP_MAX; ++i) {
        if (i < a.n && slab_g >= a.slab_end[i - 1]) {
            base = a.slab_end[i - 1];
            W    = a.W[i];
            Y    = a.Y[i];
            ldy  = a.ldy[i];
        }
    }
    slab = slab_g - base;
}

static __device__ __forceinline__ float glu_eval(int op, float gate, float up, float alpha, float limit) {
    switch (op) {
        case GGML_CUDA_AIT5V_GLU_SWIGLU:     return ggml_cuda_op_silu_single(gate) * up;
        case GGML_CUDA_AIT5V_GLU_GEGLU:      return ggml_cuda_op_gelu_single(gate) * up;
        case GGML_CUDA_AIT5V_GLU_SWIGLU_OAI: return ggml_cuda_op_swiglu_oai_single(gate, up, alpha, limit);
        default:                             return ggml_cuda_op_swiglu_clamp_single(gate, up, limit);
    }
}

// step m (0..7) of one 8-step group from its coarse words (w_prev = last word of the previous group) and fine words;
// call with a compile-time m so the multipliers and the permute fold to immediates
static __device__ __forceinline__ uint32_t decode_step(
        int m, uint32_t w_prev, uint32_t w0, uint32_t w1, uint32_t p0, uint32_t p1, uint32_t p2) {
    const int ph = m & 3;
    const uint32_t k0 = ph == 0 ? AIT5V_K0_0 : ph == 1 ? AIT5V_K0_1 : ph == 2 ? AIT5V_K0_2 : AIT5V_K0_3;
    const uint32_t k1 = ph == 0 ? AIT5V_K1_0 : ph == 1 ? AIT5V_K1_1 : ph == 2 ? AIT5V_K1_2 : AIT5V_K1_3;
    return decode_q4<3, true>(m < 4 ? w_prev : w0, m < 4 ? w0 : w1, 0x1234u + 0x1111u*(uint32_t) ph, k0, k1,
                              fine_sh3(p0, p1, p2, m));
}

// k_ait5v_t1_multi lane (row, half) of warp w: groups g0 = half*8 + 2w and g0 + 1, i.e. coarse words 4u - 1 .. 4u + 3
// (u = half*4 + w) and fine words 3*g0 .. 3*g0 + 5. The fine words start 16 B aligned on even warps and 8 B aligned on
// odd ones, so they are read as one 16 B and one 8 B load in either order.
struct t1_offs {
    int  cw_prev;
    int  cw_cur;
    int  fw_v4;
    int  fw_v2;
    bool odd;
};

static __device__ __forceinline__ t1_offs t1_lane_offs(int row, int half, int warp) {
    const int u = half*4 + warp;
    const int s = half*24 + warp*6;
    t1_offs o;
    o.odd     = (warp & 1) != 0;
    o.cw_prev = smem_cw_word(row, (4*u - 1) & 31);
    o.cw_cur  = smem_cw_word(row, 4*u);
    o.fw_v4   = smem_fw_word(row, o.odd ? s + 2 : s);
    o.fw_v2   = smem_fw_word(row, o.odd ? s : s + 4);
    return o;
}

static __device__ __forceinline__ void t1_group(
        uint32_t w_prev, uint32_t w0, uint32_t w1, uint32_t p0, uint32_t p1, uint32_t p2,
        const uint4 & xv0, const uint4 & xv1, int & dp0, int & dp1) {
    dp0 = dp4a_u8s8(decode_step(0, w_prev, w0, w1, p0, p1, p2), xv0.x, dp0);
    dp1 = dp4a_u8s8(decode_step(4, w_prev, w0, w1, p0, p1, p2), xv1.x, dp1);
    dp0 = dp4a_u8s8(decode_step(1, w_prev, w0, w1, p0, p1, p2), xv0.y, dp0);
    dp1 = dp4a_u8s8(decode_step(5, w_prev, w0, w1, p0, p1, p2), xv1.y, dp1);
    dp0 = dp4a_u8s8(decode_step(2, w_prev, w0, w1, p0, p1, p2), xv0.z, dp0);
    dp1 = dp4a_u8s8(decode_step(6, w_prev, w0, w1, p0, p1, p2), xv1.z, dp1);
    dp0 = dp4a_u8s8(decode_step(3, w_prev, w0, w1, p0, p1, p2), xv0.w, dp0);
    dp1 = dp4a_u8s8(decode_step(7, w_prev, w0, w1, p0, p1, p2), xv1.w, dp1);
}

// k_ait5v_decode_t1 integer dot of one block image for (row, half, warp): the two groups warp*2 + {0, 1} of this H256 half
static __device__ __forceinline__ int t1_dot(
        const uint32_t * img, const t1_offs & o, const uint4 (&xa)[2], const uint4 (&xb)[2]) {
    const uint32_t w_prev = img[o.cw_prev];
    const uint4 cw = *reinterpret_cast<const uint4 *>(img + o.cw_cur);
    const uint4 fv = *reinterpret_cast<const uint4 *>(img + o.fw_v4);
    const uint2 fe = *reinterpret_cast<const uint2 *>(img + o.fw_v2);
    const uint32_t f0 = o.odd ? fe.x : fv.x;
    const uint32_t f1 = o.odd ? fe.y : fv.y;
    const uint32_t f2 = o.odd ? fv.x : fv.z;
    const uint32_t f3 = o.odd ? fv.y : fv.w;
    const uint32_t f4 = o.odd ? fv.z : fe.x;
    const uint32_t f5 = o.odd ? fv.w : fe.y;
    int dp0 = 0, dp1 = 0;
    t1_group(w_prev, cw.x, cw.y, f0, f1, f2, xa[0], xb[0], dp0, dp1);
    t1_group(cw.y,   cw.z, cw.w, f3, f4, f5, xa[1], xb[1], dp0, dp1);
    return dp0 + dp1;
}

#endif // __CUDA_ARCH__ >= 800

// N = 1. GLU: slab blockIdx.x of W[0] (gate) and W[1] (up), output Y[0] = glu. Otherwise: one slab of the member that
// owns global slab blockIdx.x.
template <bool GLU>
static __global__ void __launch_bounds__(128, GLU ? 4 : 7) k_ait5v_t1_multi(
        const grp_args args,
        const int8_t * __restrict__ Xq, const float * __restrict__ Xd, const float * __restrict__ Xs,
        int K, int glu_op, float alpha, float limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NM = GLU ? 2 : 1;
    const uint8_t * Wm[NM];
    float * Y;
    int slab;
    if constexpr (GLU) {
        Wm[0] = args.W[0];
        Wm[1] = args.W[1];
        Y     = args.Y[0];
        slab  = blockIdx.x;
    } else {
        int64_t ldy_unused;
        grp_find(args, blockIdx.x, Wm[0], Y, ldy_unused, slab);
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = lane & 15;
    const int half = lane >> 4;
    const int n_blk = K >> 9;
    const int64_t slab_bytes = (int64_t) n_blk*BLK_B;
    const uint32_t * xq_tok = reinterpret_cast<const uint32_t *>(Xq);

    __shared__ __align__(16) uint8_t s_ring[2][NM][SMEM_BLK_B];

    const t1_offs offs = t1_lane_offs(row, half, warp);
    constexpr float neg_c = neg_centre_eff<3, true>();
    const uint64_t pol = l2_evict_first_pol();

    auto stage = [&](int buf, int blk) {
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            stage_blk_smem((uint32_t) __cvta_generic_to_shared(s_ring[buf][m]),
                           Wm[m] + (int64_t) slab*slab_bytes + (int64_t) blk*BLK_B, tid, pol);
        }
    };

    float acc[NM];
#pragma unroll
    for (int m = 0; m < NM; ++m) {
        acc[m] = 0.0f;
    }
    int buf = 0;
    if (n_blk > 0) {
        stage(0, 0);
        cp_async_commit();
    }

    for (int blk = 0; blk < n_blk; ++blk) {
        // activation loads do not depend on the ring, issue them ahead of the wait
        const uint32_t * xq_h = xq_tok + (blk*512 + half*256)/4;
        uint4 xa[2], xb[2];
#pragma unroll
        for (int j_loc = 0; j_loc < 2; ++j_loc) {
            const int j = warp*2 + j_loc;
            xa[j_loc] = __ldg(reinterpret_cast<const uint4 *>(xq_h + j*8 + 0));
            xb[j_loc] = __ldg(reinterpret_cast<const uint4 *>(xq_h + j*8 + 4));
        }
        const int h_idx = blk*2 + half;
        const float c_corr = (warp == 0) ? (__ldg(Xs + h_idx)*neg_c) : 0.0f;
        const float xd = __ldg(Xd + h_idx);

        cp_async_wait<0>();
        __syncthreads();
        if (blk + 1 < n_blk) {
            stage(buf ^ 1, blk + 1);
            cp_async_commit();
        }

#pragma unroll
        for (int m = 0; m < NM; ++m) {
            const uint8_t * cur = s_ring[buf][m];
            const int dp_tot = t1_dot(reinterpret_cast<const uint32_t *>(cur), offs, xa, xb);
            const float part  = fmaf((float) dp_tot, xd, c_corr);
            const float other = __shfl_xor_sync(0xFFFFFFFFu, part, 16);
            if (half == 0) {
                acc[m] = fmaf(__half2float(reinterpret_cast<const __half *>(cur + SC_OFF)[row]), part + other, acc[m]);
            }
        }
        buf ^= 1;
    }

    __syncthreads();
    float * s_red = reinterpret_cast<float *>(s_ring);
    if (half == 0) {
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            s_red[m*64 + warp*16 + row] = acc[m];
        }
    }
    __syncthreads();
    if (warp == 0 && half == 0) {
        float tot[NM];
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            tot[m] = s_red[m*64 + row] + s_red[m*64 + 16 + row] + s_red[m*64 + 32 + row] + s_red[m*64 + 48 + row];
        }
        if constexpr (GLU) {
            Y[slab*16 + row] = glu_eval(glu_op, tot[0], tot[NM - 1], alpha, limit);
        } else {
            Y[slab*16 + row] = tot[0];
        }
    }
#else
    (void) args; (void) Xq; (void) Xd; (void) Xs; (void) K; (void) glu_op; (void) alpha; (void) limit;
#endif
}

// N = 2..32 (NTILES n8 token tiles in one weight read, single 1x decode_step), same member / GLU roles as k_ait5v_t1_multi
template <int NTILES, bool GLU>
static __global__ void __launch_bounds__(128, GLU ? (NTILES <= 2 ? 4 : 2) : (NTILES == 1 ? 8 : 4)) k_ait5v_verify_multi(
        const grp_args args,
        const int8_t * __restrict__ Xq, const float * __restrict__ Xd, const float * __restrict__ Xs,
        int N, int K, int glu_op, float alpha, float limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(NTILES >= 1 && NTILES <= 4, "NTILES in {1,2,3,4}");
    constexpr int NM = GLU ? 2 : 1;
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
        grp_find(args, blockIdx.x, Wm[0], Y, ldy, slab);
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_blk  = K >> 9;
    const int n_h256 = K >> 8;
    const int64_t slab_bytes = (int64_t) n_blk*BLK_B;

    __shared__ __align__(16) uint8_t s_ring[2][NM][SMEM_BLK_B];

    // Warp w owns groups 4w .. 4w + 3 (128 K of H256 half w >> 1). Lane (g, t) holds group gq = 4w + t for rows g and
    // g + 8 and k32 step j puts its steps 2j / 2j + 1 in the MMA k slots 4t.. / 16 + 4t.., with the activation bytes of
    // the same steps in b0 / b1. A and B share the k map, so the int32 sums are the plain dot products, and each lane
    // reads its coarse / fine words once per block and 32 contiguous activation bytes per token.
    const int gq     = warp*4 + t;
    const int o_cwp  = smem_cw_word(g, (gq*2 - 1) & 31);
    const int o_cw   = smem_cw_word(g, gq*2);
    const int o_fw   = smem_fw_word(g, gq*3);
    constexpr int CW_HI = 8*AIT5V_COARSE_ROW_WORDS;
    constexpr int FW_HI = 8*SMEM_FW_ROW;
    static_assert(smem_cw_word(8, 0) - smem_cw_word(0, 0) == CW_HI && smem_cw_word(15, 4) - smem_cw_word(7, 4) == CW_HI,
                  "row g + 8 shares the CW swizzle of row g");
    constexpr float neg_c = neg_centre_eff<3, true>();
    const uint64_t pol = l2_evict_first_pol();

    auto stage = [&](int buf, int blk) {
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            stage_blk_smem((uint32_t) __cvta_generic_to_shared(s_ring[buf][m]),
                           Wm[m] + (int64_t) slab*slab_bytes + (int64_t) blk*BLK_B, tid, pol);
        }
    };

    float acc[NM][NTILES][4];
#pragma unroll
    for (int m = 0; m < NM; ++m) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            acc[m][nt][0] = 0.0f; acc[m][nt][1] = 0.0f; acc[m][nt][2] = 0.0f; acc[m][nt][3] = 0.0f;
        }
    }

    const int h256 = warp >> 1;
    const int sub  = warp & 1;

    int buf = 0;
    if (n_blk > 0) {
        stage(0, 0);
        cp_async_commit();
    }

    for (int blk = 0; blk < n_blk; ++blk) {
        // Hoist all activation loads ahead of cp_async_wait<0>() so they overlap weight staging.
        // With __launch_bounds__(128, 4) for NTILES>=2 non-GLU and (128, 2) for NTILES>=3 GLU,
        // all NTILES in {1..4} hold xlo/xhi live in registers with 0 B spills and 1x decode_step.
        uint4 xlo[NTILES], xhi[NTILES];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tok = nt*8 + g;
            xlo[nt] = make_uint4(0u, 0u, 0u, 0u);
            xhi[nt] = make_uint4(0u, 0u, 0u, 0u);
            if (tok < N) {
                const uint4 * xp = reinterpret_cast<const uint4 *>(Xq + (int64_t) tok*K + blk*512 + gq*32);
                xlo[nt] = __ldg(xp);
                xhi[nt] = __ldg(xp + 1);
            }
        }

        cp_async_wait<0>();
        __syncthreads();
        if (blk + 1 < n_blk) {
            stage(buf ^ 1, blk + 1);
            cp_async_commit();
        }

        const int h_idx = blk*2 + h256;
        constexpr bool fold_m = (GLU && NTILES >= 2);
        if constexpr (fold_m) {
            float xd0_arr[NTILES], c0_arr[NTILES], xd1_arr[NTILES], c1_arr[NTILES];
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int col0 = nt*8 + 2*t;
                const int col1 = col0 + 1;
                xd0_arr[nt] = (col0 < N) ? __ldg(Xd + (int64_t) col0*n_h256 + h_idx) : 0.0f;
                c0_arr[nt]  = (col0 < N && sub == 0) ? (__ldg(Xs + (int64_t) col0*n_h256 + h_idx)*neg_c) : 0.0f;
                xd1_arr[nt] = (col1 < N) ? __ldg(Xd + (int64_t) col1*n_h256 + h_idx) : 0.0f;
                c1_arr[nt]  = (col1 < N && sub == 0) ? (__ldg(Xs + (int64_t) col1*n_h256 + h_idx)*neg_c) : 0.0f;
            }
#pragma unroll
            for (int m = 0; m < NM; ++m) {
                const uint8_t  * cur = s_ring[buf][m];
                const uint32_t * img = reinterpret_cast<const uint32_t *>(cur);
                const __half   * sd  = reinterpret_cast<const __half *>(cur + SC_OFF);
                const float d_lo = __half2float(sd[g]);
                const float d_hi = __half2float(sd[g + 8]);

                const uint32_t wp0 = img[o_cwp];
                const uint32_t wp1 = img[o_cwp + CW_HI];
                const uint2    w0  = *reinterpret_cast<const uint2 *>(img + o_cw);
                const uint2    w1  = *reinterpret_cast<const uint2 *>(img + o_cw + CW_HI);
                const uint32_t p00 = img[o_fw + 0],         p01 = img[o_fw + 1],         p02 = img[o_fw + 2];
                const uint32_t p10 = img[o_fw + FW_HI + 0], p11 = img[o_fw + FW_HI + 1], p12 = img[o_fw + FW_HI + 2];
                int c_int[NTILES][4];
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    c_int[nt][0] = 0; c_int[nt][1] = 0; c_int[nt][2] = 0; c_int[nt][3] = 0;
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t a[4];
                    a[0] = decode_step(2*j,     wp0, w0.x, w0.y, p00, p01, p02);
                    a[1] = decode_step(2*j,     wp1, w1.x, w1.y, p10, p11, p12);
                    a[2] = decode_step(2*j + 1, wp0, w0.x, w0.y, p00, p01, p02);
                    a[3] = decode_step(2*j + 1, wp1, w1.x, w1.y, p10, p11, p12);
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const uint4 & xv = j < 2 ? xlo[nt] : xhi[nt];
                        mma_m16n8k32<true>(c_int[nt], a, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
                    }
                }
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int col0 = nt*8 + 2*t;
                    const int col1 = col0 + 1;
                    if (col0 < N) {
                        acc[m][nt][0] = fmaf(d_lo, fmaf((float) c_int[nt][0], xd0_arr[nt], c0_arr[nt]), acc[m][nt][0]);
                        acc[m][nt][2] = fmaf(d_hi, fmaf((float) c_int[nt][2], xd0_arr[nt], c0_arr[nt]), acc[m][nt][2]);
                    }
                    if (col1 < N) {
                        acc[m][nt][1] = fmaf(d_lo, fmaf((float) c_int[nt][1], xd1_arr[nt], c1_arr[nt]), acc[m][nt][1]);
                        acc[m][nt][3] = fmaf(d_hi, fmaf((float) c_int[nt][3], xd1_arr[nt], c1_arr[nt]), acc[m][nt][3]);
                    }
                }
            }
        } else {
            float d_lo[NM], d_hi[NM];
            int c_int[NM][NTILES][4];
#pragma unroll
            for (int m = 0; m < NM; ++m) {
                const uint8_t  * cur = s_ring[buf][m];
                const uint32_t * img = reinterpret_cast<const uint32_t *>(cur);
                const __half   * sd  = reinterpret_cast<const __half *>(cur + SC_OFF);
                d_lo[m] = __half2float(sd[g]);
                d_hi[m] = __half2float(sd[g + 8]);

                const uint32_t wp0 = img[o_cwp];
                const uint32_t wp1 = img[o_cwp + CW_HI];
                const uint2    w0  = *reinterpret_cast<const uint2 *>(img + o_cw);
                const uint2    w1  = *reinterpret_cast<const uint2 *>(img + o_cw + CW_HI);
                const uint32_t p00 = img[o_fw + 0],         p01 = img[o_fw + 1],         p02 = img[o_fw + 2];
                const uint32_t p10 = img[o_fw + FW_HI + 0], p11 = img[o_fw + FW_HI + 1], p12 = img[o_fw + FW_HI + 2];
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    c_int[m][nt][0] = 0; c_int[m][nt][1] = 0; c_int[m][nt][2] = 0; c_int[m][nt][3] = 0;
                }

#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t a[4];
                    a[0] = decode_step(2*j,     wp0, w0.x, w0.y, p00, p01, p02);
                    a[1] = decode_step(2*j,     wp1, w1.x, w1.y, p10, p11, p12);
                    a[2] = decode_step(2*j + 1, wp0, w0.x, w0.y, p00, p01, p02);
                    a[3] = decode_step(2*j + 1, wp1, w1.x, w1.y, p10, p11, p12);
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const uint4 & xv = j < 2 ? xlo[nt] : xhi[nt];
                        mma_m16n8k32<true>(c_int[m][nt], a, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
                    }
                }
            }

#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int col0 = nt*8 + 2*t;
                const int col1 = col0 + 1;
                if (col0 < N) {
                    const float xd0 = __ldg(Xd + (int64_t) col0*n_h256 + h_idx);
                    const float c0  = (sub == 0) ? (__ldg(Xs + (int64_t) col0*n_h256 + h_idx)*neg_c) : 0.0f;
#pragma unroll
                    for (int m = 0; m < NM; ++m) {
                        acc[m][nt][0] = fmaf(d_lo[m], fmaf((float) c_int[m][nt][0], xd0, c0), acc[m][nt][0]);
                        acc[m][nt][2] = fmaf(d_hi[m], fmaf((float) c_int[m][nt][2], xd0, c0), acc[m][nt][2]);
                    }
                }
                if (col1 < N) {
                    const float xd1 = __ldg(Xd + (int64_t) col1*n_h256 + h_idx);
                    const float c1  = (sub == 0) ? (__ldg(Xs + (int64_t) col1*n_h256 + h_idx)*neg_c) : 0.0f;
#pragma unroll
                    for (int m = 0; m < NM; ++m) {
                        acc[m][nt][1] = fmaf(d_lo[m], fmaf((float) c_int[m][nt][1], xd1, c1), acc[m][nt][1]);
                        acc[m][nt][3] = fmaf(d_hi[m], fmaf((float) c_int[m][nt][3], xd1, c1), acc[m][nt][3]);
                    }
                }
            }
        }
        buf ^= 1;
    }

    __syncthreads();
    float * s_red = reinterpret_cast<float *>(s_ring);
    constexpr int W_STRIDE = NTILES*128;
    constexpr int M_STRIDE = 4*W_STRIDE;
#pragma unroll
    for (int m = 0; m < NM; ++m) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_red[m*M_STRIDE + warp*W_STRIDE + nt*128 + lane*4 + i] = acc[m][nt][i];
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int base = nt*128 + lane*4;
            float r[NM][4];
#pragma unroll
            for (int m = 0; m < NM; ++m) {
                const float * s = s_red + m*M_STRIDE + base;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    r[m][i] = s[i] + s[W_STRIDE + i] + s[2*W_STRIDE + i] + s[3*W_STRIDE + i];
                }
            }
            float o[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                if constexpr (GLU) {
                    o[i] = glu_eval(glu_op, r[0][i], r[NM - 1][i], alpha, limit);
                } else {
                    o[i] = r[0][i];
                }
            }
            const int col0 = nt*8 + 2*t;
            const int col1 = col0 + 1;
            if (col0 < N) {
                Y[(int64_t) col0*ldy + slab*16 + g]     = o[0];
                Y[(int64_t) col0*ldy + slab*16 + g + 8] = o[2];
            }
            if (col1 < N) {
                Y[(int64_t) col1*ldy + slab*16 + g]     = o[1];
                Y[(int64_t) col1*ldy + slab*16 + g + 8] = o[3];
            }
        }
    }
#else
    (void) args; (void) Xq; (void) Xd; (void) Xs; (void) N; (void) K; (void) glu_op; (void) alpha; (void) limit;
#endif
}

// Half-slab (8 rows/CTA, 128 threads, 1 group/thread) N=1 kernel for AIT5V:
//   - Half the SMEM (5,408 B vs 10,816 B) -> up to 12 CTAs/SM & 64 KiB L1 cache
//   - 2x grid granularity (832 vs 416 CTAs on M=6656) cuts the 6-vs-5 slab tail imbalance in half!
//   - Zero Split-K atomics, zero redundant DRAM reads, 1 cp.async.cg.L2::evict_first per thread.
//   - Kill switch: GGML_CUDA_AIT5V_T1_8R=0 (respects LLAMA_DEFAULTS=legacy).
static __global__ void __launch_bounds__(128, 8) k_ait5v_t1_8r(
        const uint8_t * __restrict__ W,
        float * __restrict__ Y,
        const int8_t * __restrict__ Xq, const float * __restrict__ Xd, const float * __restrict__ Xs,
        int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int HALF_CW_B  = 8 * AIT5V_COARSE_ROW_WORDS * 4; // 1024 B (64 x 16 B)
    constexpr int HALF_FW_B  = 8 * AIT5V_FINE_ROW_WORDS * 4;   // 1536 B (96 x 16 B)
    constexpr int HALF_SC_B  = 8 * 2;                          //   16 B ( 1 x 16 B)
    constexpr int SMEM_SC_O  = 0;
    constexpr int SMEM_CW_O  = 16;
    constexpr int SMEM_FW_O  = 16 + HALF_CW_B;                 // 1040 B
    constexpr int HALF_SM_B  = SMEM_FW_O + 8 * SMEM_FW_ROW * 4; // 2704 B

    const int h_slab = blockIdx.x;
    const int slab   = h_slab >> 1;
    const int hi     = h_slab & 1; // 0 = rows 0..7, 1 = rows 8..15
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int row    = lane & 7;
    const int h256   = (lane >> 3) & 1;
    const int sub    = warp * 2 + (lane >> 4); // 0..7 within H256 half
    const int grp    = h256 * 8 + sub;         // 0..15 within 512-col block
    const int n_blk  = K >> 9;
    const int64_t slab_bytes = (int64_t) n_blk * BLK_B;
    const uint8_t * slab_ptr = W + (int64_t) slab * slab_bytes;
    const uint32_t * xq_tok  = reinterpret_cast<const uint32_t *>(Xq);

    __shared__ __align__(16) uint8_t s_ring[2][HALF_SM_B];
    const uint64_t pol = l2_evict_first_pol();

    auto stage_half = [&](int buf, int blk) {
        const uint32_t sm = (uint32_t) __cvta_generic_to_shared(s_ring[buf]);
        const uint8_t * bp = slab_ptr + (int64_t) blk * BLK_B;
        if (tid < 64) {
            const int r = tid >> 3, c = tid & 7;
            const int swc = c ^ cw_swz(r);
            cp_async_cg16_ef(sm + (uint32_t) (SMEM_CW_O + (r * 32 + swc * 4) * 4),
                             bp + CW_OFF + hi * HALF_CW_B + tid * 16, pol);
        }
        if (tid < 96) {
            const int r = tid / 12, c = tid % 12;
            cp_async_cg16_ef(sm + (uint32_t) (SMEM_FW_O + (r * SMEM_FW_ROW + c * 4) * 4),
                             bp + FW_OFF + hi * HALF_FW_B + tid * 16, pol);
        }
        if (tid == 0) {
            cp_async_cg16_ef(sm + SMEM_SC_O, bp + SC_OFF + hi * HALF_SC_B, pol);
        }
    };

    const int cw_prev_off = SMEM_CW_O / 4 + row * 32 + (((((grp * 2 - 1) & 31) >> 2) ^ cw_swz(row)) << 2) + ((grp * 2 - 1) & 3);
    const int cw0_off     = SMEM_CW_O / 4 + row * 32 + ((((grp * 2) >> 2) ^ cw_swz(row)) << 2) + ((grp * 2) & 3);
    const int cw1_off     = SMEM_CW_O / 4 + row * 32 + ((((grp * 2 + 1) >> 2) ^ cw_swz(row)) << 2) + ((grp * 2 + 1) & 3);
    const int fw_off      = SMEM_FW_O / 4 + row * SMEM_FW_ROW + grp * 3;
    constexpr float neg_c = neg_centre_eff<3, true>();

    float acc = 0.0f;
    int buf = 0;
    if (n_blk > 0) {
        stage_half(0, 0);
        cp_async_commit();
    }

    for (int blk = 0; blk < n_blk; ++blk) {
        const uint32_t * xp = xq_tok + (blk * 512 + grp * 32) / 4;
        const uint4 xv0 = __ldg(reinterpret_cast<const uint4 *>(xp + 0));
        const uint4 xv1 = __ldg(reinterpret_cast<const uint4 *>(xp + 4));
        const int h_idx = blk * 2 + h256;
        const float xd  = __ldg(Xd + h_idx);
        const float c_corr = (sub == 0) ? (__ldg(Xs + h_idx) * neg_c) : 0.0f;

        cp_async_wait<0>();
        __syncthreads();
        if (blk + 1 < n_blk) {
            stage_half(buf ^ 1, blk + 1);
            cp_async_commit();
        }
        const uint8_t  * cur = s_ring[buf];
        const uint32_t * img = reinterpret_cast<const uint32_t *>(cur);
        const uint32_t w_prev = img[cw_prev_off];
        const uint32_t w0     = img[cw0_off];
        const uint32_t w1     = img[cw1_off];
        const uint32_t p0     = img[fw_off + 0];
        const uint32_t p1     = img[fw_off + 1];
        const uint32_t p2     = img[fw_off + 2];
        int dp0 = 0, dp1 = 0;
        t1_group(w_prev, w0, w1, p0, p1, p2, xv0, xv1, dp0, dp1);
        const float part = fmaf((float) (dp0 + dp1), xd, c_corr);
        acc = fmaf(__half2float(reinterpret_cast<const __half *>(cur + SMEM_SC_O)[row]), part, acc);
        buf ^= 1;
    }

    // Reduce across 16 threads sharing `row` (h256=0..1, sub=0..7)
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
    __syncthreads();
    float * s_red = reinterpret_cast<float *>(s_ring);
    if ((lane >> 3) == 0) s_red[warp * 8 + row] = acc;
    __syncthreads();
    if (warp == 0 && (lane >> 3) == 0) {
        Y[slab * 16 + hi * 8 + row] = s_red[row] + s_red[8 + row] + s_red[16 + row] + s_red[24 + row];
    }
#else
    (void) W; (void) Y; (void) Xq; (void) Xd; (void) Xs; (void) K;
#endif
}

template <bool GLU>
static void launch_small(const grp_args & a, int n_slabs, int64_t N, int64_t K,
                         const int8_t * Xq, const float * Xd, const float * Xs,
                         int glu_op, float alpha, float limit, cudaStream_t stream) {
    if (N == 1) {
        if constexpr (!GLU) {
            static const bool use_8r = ait5v_env_on("GGML_CUDA_AIT5V_T1_8R");
            if (use_8r && a.n == 1 && n_slabs <= 328) {
                static std::atomic<uint32_t> c_8r{0};
                set_l1_preserving_carveout(k_ait5v_t1_8r, 128, c_8r);
                k_ait5v_t1_8r<<<n_slabs * 2, 128, 0, stream>>>(a.W[0], a.Y[0], Xq, Xd, Xs, (int) K);
                CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
        static std::atomic<uint32_t> c_t1{0};
        set_l1_preserving_carveout(k_ait5v_t1_multi<GLU>, 128, c_t1);
        k_ait5v_t1_multi<GLU><<<n_slabs, 128, 0, stream>>>(a, Xq, Xd, Xs, (int) K, glu_op, alpha, limit);
    } else if (N <= 8) {
        static std::atomic<uint32_t> c_v1{0};
        set_l1_preserving_carveout(k_ait5v_verify_multi<1, GLU>, 128, c_v1);
        k_ait5v_verify_multi<1, GLU><<<n_slabs, 128, 0, stream>>>(a, Xq, Xd, Xs, (int) N, (int) K, glu_op, alpha, limit);
    } else if (N <= 16) {
        static std::atomic<uint32_t> c_v2{0};
        set_l1_preserving_carveout(k_ait5v_verify_multi<2, GLU>, 128, c_v2);
        k_ait5v_verify_multi<2, GLU><<<n_slabs, 128, 0, stream>>>(a, Xq, Xd, Xs, (int) N, (int) K, glu_op, alpha, limit);
    } else if (N <= 24) {
        static std::atomic<uint32_t> c_v3{0};
        set_l1_preserving_carveout(k_ait5v_verify_multi<3, GLU>, 128, c_v3);
        k_ait5v_verify_multi<3, GLU><<<n_slabs, 128, 0, stream>>>(a, Xq, Xd, Xs, (int) N, (int) K, glu_op, alpha, limit);
    } else {
        static std::atomic<uint32_t> c_v4{0};
        set_l1_preserving_carveout(k_ait5v_verify_multi<4, GLU>, 128, c_v4);
        k_ait5v_verify_multi<4, GLU><<<n_slabs, 128, 0, stream>>>(a, Xq, Xd, Xs, (int) N, (int) K, glu_op, alpha, limit);
    }
    CUDA_CHECK(cudaGetLastError());
}

// pool scratch for ggml_cuda_ait5v_prep_q8 of N x K activations (same layout as ggml_cuda_op_mul_mat_ait5v)
struct prep_buf {
    ggml_cuda_pool_alloc<uint8_t> mem;
    int8_t * xq = nullptr;
    float  * xd = nullptr;
    float  * xs = nullptr;

    prep_buf(ggml_backend_cuda_context & ctx, const float * X, int64_t N, int64_t K) : mem(ctx.pool()) {
        const size_t xq_b = (size_t) N*(size_t) K;
        const size_t xd_b = (size_t) N*(size_t) (K >> 8)*sizeof(float);
        const size_t xq_p = (xq_b + 255u) & ~(size_t) 255u;
        const size_t xd_p = (xd_b + 255u) & ~(size_t) 255u;
        mem.alloc(xq_p + 2u*xd_p);
        xq = reinterpret_cast<int8_t *>(mem.get());
        xd = reinterpret_cast<float *>(mem.get() + xq_p);
        xs = reinterpret_cast<float *>(mem.get() + xq_p + xd_p);
        ggml_cuda_ait5v_prep_q8(X, N, K, xq, xd, xs, ctx.stream());
    }
};

static bool on_device(const ggml_backend_cuda_context & ctx, const ggml_tensor * w) {
    return w->buffer != nullptr && w->buffer->buft == ggml_backend_cuda_buffer_type(ctx.device);
}

static bool overlaps(const ggml_tensor * a, const ggml_tensor * b) {
    const uintptr_t a0 = (uintptr_t) a->data, b0 = (uintptr_t) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

} // namespace ait5v_mm

void ggml_cuda_ait5v_mm_small(
        const uint8_t * const * W, float * const * Y, const int64_t * ldy, const int64_t * M, int n,
        int64_t N, int64_t K, const int8_t * Xq, const float * Xd, const float * Xs, cudaStream_t stream) {
    GGML_ASSERT(n >= 1 && n <= ait5v_mm::GRP_MAX && N >= 1 && N <= ggml_cuda_ait5v_small_max_n() && K > 0 && (K % 512) == 0);
    ait5v_mm::grp_args a = {};
    int slabs = 0;
    for (int i = 0; i < n; ++i) {
        GGML_ASSERT(M[i] > 0 && (M[i] % 16) == 0);
        slabs += (int) (M[i]/16);
        a.W[i]        = W[i];
        a.Y[i]        = Y[i];
        a.ldy[i]      = ldy[i];
        a.slab_end[i] = slabs;
    }
    a.n = n;
    ait5v_mm::launch_small<false>(a, slabs, N, K, Xq, Xd, Xs, 0, 0.0f, 0.0f, stream);
}

void ggml_cuda_ait5v_glu_small(
        const uint8_t * Wg, const uint8_t * Wu, float * Y, int64_t ldy, int64_t M, int64_t N, int64_t K,
        const int8_t * Xq, const float * Xd, const float * Xs, int glu_op, float alpha, float limit, cudaStream_t stream) {
    GGML_ASSERT(N >= 1 && N <= ggml_cuda_ait5v_small_max_n() && K > 0 && (K % 512) == 0 && M > 0 && (M % 16) == 0);
    ait5v_mm::grp_args a = {};
    a.W[0]        = Wg;
    a.W[1]        = Wu;
    a.Y[0]        = Y;
    a.ldy[0]      = ldy;
    a.slab_end[0] = (int) (M/16);
    a.n           = 1;
    ait5v_mm::launch_small<true>(a, (int) (M/16), N, K, Xq, Xd, Xs, glu_op, alpha, limit, stream);
}

bool ggml_cuda_ait5v_dense_glu_try(
        ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * glu) {
    if (!ggml_cuda_ait5v_glu_enabled() || gate == nullptr || up == nullptr || glu == nullptr ||
            gate->op != GGML_OP_MUL_MAT || up->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU) {
        return false;
    }
    if (glu->src[0] != gate || glu->src[1] != up || ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    int glu_op = -1;
    switch (ggml_get_glu_op(glu)) {
        case GGML_GLU_OP_SWIGLU:       glu_op = GGML_CUDA_AIT5V_GLU_SWIGLU;       break;
        case GGML_GLU_OP_GEGLU:        glu_op = GGML_CUDA_AIT5V_GLU_GEGLU;        break;
        case GGML_GLU_OP_SWIGLU_OAI:   glu_op = GGML_CUDA_AIT5V_GLU_SWIGLU_OAI;   break;
        case GGML_GLU_OP_SWIGLU_CLAMP: glu_op = GGML_CUDA_AIT5V_GLU_SWIGLU_CLAMP; break;
        default: return false;
    }
    const ggml_tensor * wg   = gate->src[0];
    const ggml_tensor * wu   = up->src[0];
    const ggml_tensor * src1 = gate->src[1];
    if (wg == nullptr || wu == nullptr || src1 == nullptr || up->src[1] != src1 ||
            wg->type != wu->type || !ggml_is_aitv(wg->type)) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_ait5v_supported(gate, cc) || !ggml_cuda_ait5v_supported(up, cc) ||
            !ait5v_mm::on_device(ctx, wg) || !ait5v_mm::on_device(ctx, wu)) {
        return false;
    }
    const int64_t K = wg->ne[0];
    const int64_t M = wg->ne[1];
    const int64_t N = src1->ne[1]*src1->ne[2]*src1->ne[3];
    const int64_t max_n = (wg->type == GGML_TYPE_AIT4V_U2_512) ? 16 : ggml_cuda_ait5v_small_max_n();
    const bool wide = wg->type == GGML_TYPE_AIT5V_U2_512 && N > ggml_cuda_ait5v_small_max_n() && N <= 64 && ggml_cuda_wide64_verify_enabled();
    if (N < 1 || (N > max_n && !wide) || wu->ne[0] != K || wu->ne[1] != M || src1->ne[0] != K ||
            gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 ||
            glu->ne[0] != M || ggml_nelements(glu) != M*N ||
            !ggml_is_contiguous(src1) || !ggml_is_contiguous(glu) || ait5v_mm::overlaps(glu, src1)) {
        return false;
    }

    ait5v_mm::prep_buf x(ctx, static_cast<const float *>(src1->data), N, K);
    if (wide) {
        return ggml_cuda_wide64_ait5v_glu_try(
            static_cast<const uint8_t *>(wg->data), static_cast<const uint8_t *>(wu->data),
            static_cast<float *>(glu->data), glu->nb[1]/(int64_t) sizeof(float), M, N, K,
            x.xq, x.xd, x.xs, glu_op, ggml_get_op_params_f32(glu, 2), ggml_get_op_params_f32(glu, 3), ctx.device, ctx.stream());
    }
    if (wg->type == GGML_TYPE_AIT4V_U2_512) {
        ggml_cuda_ait4v_glu_small(
            static_cast<const uint8_t *>(wg->data), static_cast<const uint8_t *>(wu->data),
            static_cast<float *>(glu->data), glu->nb[1]/(int64_t) sizeof(float), M, N, K,
            x.xq, x.xd, x.xs, glu_op, ggml_get_op_params_f32(glu, 2), ggml_get_op_params_f32(glu, 3), ctx.stream());
    } else {
        ggml_cuda_ait5v_glu_small(
            static_cast<const uint8_t *>(wg->data), static_cast<const uint8_t *>(wu->data),
            static_cast<float *>(glu->data), glu->nb[1]/(int64_t) sizeof(float), M, N, K,
            x.xq, x.xd, x.xs, glu_op, ggml_get_op_params_f32(glu, 2), ggml_get_op_params_f32(glu, 3), ctx.stream());
    }
    return true;
}

bool ggml_cuda_ait5v_group_try(ggml_backend_cuda_context & ctx, ggml_tensor * const * dsts, int n) {
    if (!ggml_cuda_ait5v_group_enabled() || n < 2 || n > ait5v_mm::GRP_MAX) {
        return false;
    }
    const ggml_tensor * src1 = dsts[0]->src[1];
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (src1 == nullptr || src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1)) {
        return false;
    }
    const int64_t K = src1->ne[0];
    const int64_t N = src1->ne[1]*src1->ne[2]*src1->ne[3];
    if (N < 1 || N > INT32_MAX) {
        return false;
    }
    const ggml_type wtype = dsts[0]->src[0] ? dsts[0]->src[0]->type : GGML_TYPE_COUNT;
    if (!ggml_is_aitv(wtype)) {
        return false;
    }
    const uint8_t * W[ait5v_mm::GRP_MAX];
    float         * Y[ait5v_mm::GRP_MAX];
    int64_t         ldy[ait5v_mm::GRP_MAX];
    int64_t         M[ait5v_mm::GRP_MAX];
    for (int i = 0; i < n; ++i) {
        const ggml_tensor * d = dsts[i];
        const ggml_tensor * w = d->src[0];
        if (d->op != GGML_OP_MUL_MAT || d->src[1] != src1 || w == nullptr || w->type != wtype ||
                w->ne[0] != K || !ggml_cuda_ait5v_supported(d, cc) || !ait5v_mm::on_device(ctx, w) ||
                d->type != GGML_TYPE_F32 || d->ne[0] != w->ne[1] || d->nb[0] != (int64_t) sizeof(float) ||
                ggml_nelements(d) != w->ne[1]*N || !ggml_is_contiguous(d)) {
            return false;
        }
        W[i]   = static_cast<const uint8_t *>(w->data);
        Y[i]   = static_cast<float *>(d->data);
        ldy[i] = d->nb[1]/(int64_t) sizeof(float);
        M[i]   = w->ne[1];
    }

    const bool wide = wtype == GGML_TYPE_AIT5V_U2_512 && N > ggml_cuda_ait5v_small_max_n() && N <= 64 && ggml_cuda_wide64_verify_enabled();

    cudaStream_t stream = ctx.stream();
    ait5v_mm::prep_buf x(ctx, static_cast<const float *>(src1->data), N, K);
    const int64_t max_n = (wtype == GGML_TYPE_AIT4V_U2_512) ? 16 : ggml_cuda_ait5v_small_max_n();
    if (N <= max_n) {
        if (wtype == GGML_TYPE_AIT4V_U2_512) {
            ggml_cuda_ait4v_mm_small(W, Y, ldy, M, n, N, K, x.xq, x.xd, x.xs, stream);
        } else {
            ggml_cuda_ait5v_mm_small(W, Y, ldy, M, n, N, K, x.xq, x.xd, x.xs, stream);
        }
    } else {
        int i0 = 0;
        if (wide) {
            // a lowered GGML_CUDA_AIT5V_IGEMM_MIN_N keeps its priority
            if (ggml_cuda_ait5v_igemm_try(ctx, W[0], x.xq, x.xd, x.xs, Y[0], ldy[0], M[0], N, K, stream)) {
                i0 = 1;
            } else if (ggml_cuda_wide64_ait5v_group_try(W, Y, ldy, M, n, N, K, x.xq, x.xd, x.xs, ctx.device, stream)) {
                return true;
            }
        }
        for (int i = i0; i < n; ++i) {
            if (wtype == GGML_TYPE_AIT4V_U2_512) {
                if (!ggml_cuda_aitv_igemm_try(ctx, wtype, W[i], x.xq, x.xd, x.xs, Y[i], M[i], N, K, ldy[i], stream)) {
                    ggml_cuda_ait4v_mul_mat_raw(W[i], x.xq, x.xd, x.xs, Y[i], M[i], N, K, ldy[i], 0, stream);
                }
            } else if (!ggml_cuda_ait5v_igemm_try(ctx, W[i], x.xq, x.xd, x.xs, Y[i], ldy[i], M[i], N, K, stream) &&
                    !(wide && ggml_cuda_wide64_ait5v_verify_try(W[i], x.xq, x.xd, x.xs, Y[i], M[i], N, K, ldy[i], 0, ctx.device, stream))) {
                ggml_cuda_ait5v_mul_mat_raw(W[i], x.xq, x.xd, x.xs, Y[i], M[i], N, K, ldy[i], 0, stream);
            }
        }
    }
    return true;
}

#endif // NVIDIA CUDA
