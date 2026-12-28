// AIT4V_U2_512 (type 133, 4.03125 bpw) grouped and fused-GLU decode / verify launches, see ait5v-glu.cuh.

#include "ait5v-glu.cuh"
#include "ait5v.cuh"
#include "unary.cuh"
#include "ggml-ait5v.h"
#include "ggml-backend-impl.h"

#include <cstdint>

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

void ggml_cuda_ait4v_mm_small(const uint8_t * const *, float * const *, const int64_t *, const int64_t *, int,
                              int64_t, int64_t, const int8_t *, const float *, const float *, cudaStream_t) {
    GGML_ABORT("GGML_TYPE_AIT4V_U2_512 CUDA kernels require NVIDIA SM >= 8.0");
}

void ggml_cuda_ait4v_glu_small(const uint8_t *, const uint8_t *, float *, int64_t, int64_t, int64_t, int64_t,
                               const int8_t *, const float *, const float *, int, float, float, cudaStream_t) {
    GGML_ABORT("GGML_TYPE_AIT4V_U2_512 CUDA kernels require NVIDIA SM >= 8.0");
}

#else // NVIDIA CUDA

#include "ait5v-kern.cuh"

namespace ait4v_mm {

using namespace ait5v_kern;

constexpr int GRP_MAX = GGML_CUDA_AIT5V_GRP_MAX;

static constexpr int BLK_B_4V       = AIT4V_BLOCK_BYTES; // 4128 B = 258 x 16 B
static constexpr int SMEM_FW_ROW_4V = AIT4V_FINE_ROW_WORDS + 4; // 36 words (row r starts at bank 4*r mod 32)
static constexpr int SMEM_BLK_B_4V  = FW_OFF + AIT5V_SLAB_ROWS * SMEM_FW_ROW_4V * 4; // 4384 B

static_assert(AIT4V_SCALE_BYTES == AIT5V_SCALE_BYTES && AIT4V_COARSE_BYTES == AIT5V_COARSE_BYTES,
              "AIT4V and AIT5V share scale and coarse layout");
static_assert(AIT4V_FINE_BYTES == 2048 && SMEM_BLK_B_4V % 16 == 0, "AIT4V fine plane and SMEM alignment");

static __host__ __device__ constexpr int smem_fw4_word(int row, int w) {
    return FW_OFF/4 + row*SMEM_FW_ROW_4V + w;
}

static __host__ __device__ constexpr int smem_cw_chunk_off(int i) {
    return smem_cw_word(i >> 3, (i & 7) << 2)*4;
}

static __host__ __device__ constexpr int smem_fw4_chunk_off(int i) {
    return smem_fw4_word(i >> 3, (i & 7) << 2)*4;
}

struct grp_args {
    const uint8_t * W[GRP_MAX];
    float         * Y[GRP_MAX];
    int64_t         ldy[GRP_MAX];
    int             slab_end[GRP_MAX];
    int             n;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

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

static __device__ __forceinline__ void stage_blk_smem_4v(uint32_t sm, const uint8_t * src, int tid, uint64_t pol) {
    cp_async_cg16_ef(sm + (uint32_t) smem_cw_chunk_off(tid),  src + CW_OFF + tid*16, pol);
    cp_async_cg16_ef(sm + (uint32_t) smem_fw4_chunk_off(tid), src + FW_OFF + tid*16, pol);
    if (tid < CW_OFF/16) {
        cp_async_cg16_ef(sm + (uint32_t) (tid*16), src + tid*16, pol);
    }
}

// AIT4V_U2_512 step decoder: sc = 3, delta = 16, q in [0..228], centre = AIT4V_CENTRE (114.0).
static __device__ __forceinline__ uint32_t decode_step_4v(
        int m, uint32_t w_prev, uint32_t w0, uint32_t w1, uint32_t p0, uint32_t p1) {
    const int ph = m & 3;
    const uint32_t k0 = ph == 0 ? AIT5V_K0_0 : ph == 1 ? AIT5V_K0_1 : ph == 2 ? AIT5V_K0_2 : AIT5V_K0_3;
    const uint32_t k1 = ph == 0 ? AIT5V_K1_0 : ph == 1 ? AIT5V_K1_1 : ph == 2 ? AIT5V_K1_2 : AIT5V_K1_3;
    const uint32_t st = ptx_prmt(m < 4 ? w_prev : w0, m < 4 ? w0 : w1, 0x1234u + 0x1111u*(uint32_t) ph);
    const uint32_t a  = st * k0;
    const uint32_t b  = st * k1;
    const uint32_t qa = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
    const uint32_t qb = b - 15u * ((b >> 4) & 0x0F0F0F0Fu);
    const uint32_t lo_w = (m < 4) ? p0 : p1;
    const uint32_t fine = ((lo_w >> (ph << 1)) & 0x03030303u) << 4;
    return (qa + qb) * 3u + fine;
}

struct t1_offs_4v {
    int cw_prev;
    int cw_cur;
    int fw_v4;
};

static __device__ __forceinline__ t1_offs_4v t1_lane_offs_4v(int row, int half, int warp) {
    const int u = half*4 + warp;
    t1_offs_4v o;
    o.cw_prev = smem_cw_word(row, (4*u - 1) & 31);
    o.cw_cur  = smem_cw_word(row, 4*u);
    o.fw_v4   = smem_fw4_word(row, 4*u); // 2 groups x 2 words/group = 4 words, always 16 B aligned
    return o;
}

static __device__ __forceinline__ void t1_group_4v(
        uint32_t w_prev, uint32_t w0, uint32_t w1, uint32_t p0, uint32_t p1,
        const uint4 & xv0, const uint4 & xv1, int & dp0, int & dp1) {
    dp0 = dp4a_u8s8(decode_step_4v(0, w_prev, w0, w1, p0, p1), xv0.x, dp0);
    dp1 = dp4a_u8s8(decode_step_4v(4, w_prev, w0, w1, p0, p1), xv1.x, dp1);
    dp0 = dp4a_u8s8(decode_step_4v(1, w_prev, w0, w1, p0, p1), xv0.y, dp0);
    dp1 = dp4a_u8s8(decode_step_4v(5, w_prev, w0, w1, p0, p1), xv1.y, dp1);
    dp0 = dp4a_u8s8(decode_step_4v(2, w_prev, w0, w1, p0, p1), xv0.z, dp0);
    dp1 = dp4a_u8s8(decode_step_4v(6, w_prev, w0, w1, p0, p1), xv1.z, dp1);
    dp0 = dp4a_u8s8(decode_step_4v(3, w_prev, w0, w1, p0, p1), xv0.w, dp0);
    dp1 = dp4a_u8s8(decode_step_4v(7, w_prev, w0, w1, p0, p1), xv1.w, dp1);
}

static __device__ __forceinline__ int t1_dot_4v(
        const uint32_t * img, const t1_offs_4v & o, const uint4 (&xa)[2], const uint4 (&xb)[2]) {
    const uint32_t w_prev = img[o.cw_prev];
    const uint4 cw = *reinterpret_cast<const uint4 *>(img + o.cw_cur);
    const uint4 fv = *reinterpret_cast<const uint4 *>(img + o.fw_v4);
    int dp0 = 0, dp1 = 0;
    t1_group_4v(w_prev, cw.x, cw.y, fv.x, fv.y, xa[0], xb[0], dp0, dp1);
    t1_group_4v(cw.y,   cw.z, cw.w, fv.z, fv.w, xa[1], xb[1], dp0, dp1);
    return dp0 + dp1;
}

#endif // __CUDA_ARCH__ >= 800

template <bool GLU>
static __global__ void __launch_bounds__(128, GLU ? 4 : 8) k_ait4v_t1_multi(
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
    const int64_t slab_bytes = (int64_t) n_blk*BLK_B_4V;
    const uint32_t * xq_tok = reinterpret_cast<const uint32_t *>(Xq);

    __shared__ __align__(16) uint8_t s_ring[2][NM][SMEM_BLK_B_4V];

    const t1_offs_4v offs = t1_lane_offs_4v(row, half, warp);
    constexpr float neg_c = -AIT4V_CENTRE;
    const uint64_t pol = l2_evict_first_pol();

    auto stage = [&](int buf, int blk) {
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            stage_blk_smem_4v((uint32_t) __cvta_generic_to_shared(s_ring[buf][m]),
                              Wm[m] + (int64_t) slab*slab_bytes + (int64_t) blk*BLK_B_4V, tid, pol);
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
            const int dp_tot = t1_dot_4v(reinterpret_cast<const uint32_t *>(cur), offs, xa, xb);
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

template <int NTILES, bool GLU>
static __global__ void __launch_bounds__(128, GLU ? (NTILES == 1 ? 4 : 3) : (NTILES == 1 ? 8 : 7)) k_ait4v_verify_multi(
        const grp_args args,
        const int8_t * __restrict__ Xq, const float * __restrict__ Xd, const float * __restrict__ Xs,
        int N, int K, int glu_op, float alpha, float limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(NTILES == 1 || NTILES == 2, "NTILES in {1,2}");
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
    const int64_t slab_bytes = (int64_t) n_blk*BLK_B_4V;

    __shared__ __align__(16) uint8_t s_ring[2][NM][SMEM_BLK_B_4V];

    const int gq     = warp*4 + t;
    const int o_cwp  = smem_cw_word(g, (gq*2 - 1) & 31);
    const int o_cw   = smem_cw_word(g, gq*2);
    const int o_fw   = smem_fw4_word(g, gq*2);
    constexpr int CW_HI = 8*AIT5V_COARSE_ROW_WORDS;
    constexpr int FW_HI = 8*SMEM_FW_ROW_4V;
    constexpr float neg_c = -AIT4V_CENTRE;
    const uint64_t pol = l2_evict_first_pol();

    auto stage = [&](int buf, int blk) {
#pragma unroll
        for (int m = 0; m < NM; ++m) {
            stage_blk_smem_4v((uint32_t) __cvta_generic_to_shared(s_ring[buf][m]),
                              Wm[m] + (int64_t) slab*slab_bytes + (int64_t) blk*BLK_B_4V, tid, pol);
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
            const uint2    p0  = *reinterpret_cast<const uint2 *>(img + o_fw);
            const uint2    p1  = *reinterpret_cast<const uint2 *>(img + o_fw + FW_HI);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                c_int[m][nt][0] = 0; c_int[m][nt][1] = 0; c_int[m][nt][2] = 0; c_int[m][nt][3] = 0;
            }

#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t a[4];
                a[0] = decode_step_4v(2*j,     wp0, w0.x, w0.y, p0.x, p0.y);
                a[1] = decode_step_4v(2*j,     wp1, w1.x, w1.y, p1.x, p1.y);
                a[2] = decode_step_4v(2*j + 1, wp0, w0.x, w0.y, p0.x, p0.y);
                a[3] = decode_step_4v(2*j + 1, wp1, w1.x, w1.y, p1.x, p1.y);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const uint4 & xv = j < 2 ? xlo[nt] : xhi[nt];
                    mma_m16n8k32<true>(c_int[m][nt], a, (j & 1) ? xv.z : xv.x, (j & 1) ? xv.w : xv.y);
                }
            }
        }

        const int h_idx = blk*2 + h256;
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

template <bool GLU>
static void launch_small_4v(const grp_args & a, int n_slabs, int64_t N, int64_t K,
                            const int8_t * Xq, const float * Xd, const float * Xs,
                            int glu_op, float alpha, float limit, cudaStream_t stream) {
    if (N == 1) {
        static std::atomic<uint32_t> c_t1{0};
        set_l1_preserving_carveout(k_ait4v_t1_multi<GLU>, 128, c_t1);
        k_ait4v_t1_multi<GLU><<<n_slabs, 128, 0, stream>>>(a, Xq, Xd, Xs, (int) K, glu_op, alpha, limit);
    } else if (N <= 8) {
        static std::atomic<uint32_t> c_v1{0};
        set_l1_preserving_carveout(k_ait4v_verify_multi<1, GLU>, 128, c_v1);
        k_ait4v_verify_multi<1, GLU><<<n_slabs, 128, 0, stream>>>(a, Xq, Xd, Xs, (int) N, (int) K, glu_op, alpha, limit);
    } else {
        static std::atomic<uint32_t> c_v2{0};
        set_l1_preserving_carveout(k_ait4v_verify_multi<2, GLU>, 128, c_v2);
        k_ait4v_verify_multi<2, GLU><<<n_slabs, 128, 0, stream>>>(a, Xq, Xd, Xs, (int) N, (int) K, glu_op, alpha, limit);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ait4v_mm

void ggml_cuda_ait4v_mm_small(
        const uint8_t * const * W, float * const * Y, const int64_t * ldy, const int64_t * M, int n,
        int64_t N, int64_t K, const int8_t * Xq, const float * Xd, const float * Xs, cudaStream_t stream) {
    GGML_ASSERT(n >= 1 && n <= ait4v_mm::GRP_MAX && N >= 1 && N <= 16 && K > 0 && (K % 512) == 0);
    ait4v_mm::grp_args a = {};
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
    ait4v_mm::launch_small_4v<false>(a, slabs, N, K, Xq, Xd, Xs, 0, 0.0f, 0.0f, stream);
}

void ggml_cuda_ait4v_glu_small(
        const uint8_t * Wg, const uint8_t * Wu, float * Y, int64_t ldy, int64_t M, int64_t N, int64_t K,
        const int8_t * Xq, const float * Xd, const float * Xs, int glu_op, float alpha, float limit, cudaStream_t stream) {
    GGML_ASSERT(N >= 1 && N <= 16 && K > 0 && (K % 512) == 0 && M > 0 && (M % 16) == 0);
    ait4v_mm::grp_args a = {};
    a.W[0]        = Wg;
    a.W[1]        = Wu;
    a.Y[0]        = Y;
    a.ldy[0]      = ldy;
    a.slab_end[0] = (int) (M/16);
    a.n           = 1;
    ait4v_mm::launch_small_4v<true>(a, (int) (M/16), N, K, Xq, Xd, Xs, glu_op, alpha, limit, stream);
}

#endif // NVIDIA CUDA
