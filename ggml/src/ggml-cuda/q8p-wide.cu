#include "q8p-wide.cuh"
#include "q8a16.cuh"
#include "q8p.cuh"

#include <atomic>
#include <climits>
#include <cstdlib>

// GGML_CUDA_Q8P_WIDE:
//   0 = off (fallback to mul_mat_q)
//   1 = Ampere FP16 Tensor Core HILO (~21-bit mantissa precision, per-32 dynamic rescaling, coalesced cp.async.cg, 1 launch) [default]
//   2 = Ampere FP16 Tensor Core plain FP16 (per-32 dynamic rescaling, coalesced cp.async.cg, 1 launch)
//   3 = balanced <=8-col scalar k_q8p_mmv slices (0-ULP FP32 precision)
static int q8p_wide_mode() {
    static const int m = [] {
        if (const char * e = std::getenv("GGML_CUDA_Q8P_WIDE"); e && *e) {
            return std::atoi(e);
        }
        if (const char * e = std::getenv("GGML_CUDA_Q4_MU_WIDE"); e && *e) {
            return std::atoi(e) != 0 ? 1 : 0;
        }
        return 1;
    }();
    return m;
}

bool ggml_cuda_q8p_wide_enabled() {
    return q8p_wide_mode() != 0;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include "q8a16-kern.cuh"
#include "q8tc-kern.cuh"

namespace q8p_wide {

// Single-launch Ampere FP16 Tensor Core matmul over planar Q8P weights for T = 9..32 (NT = ceil(T/8) in {2,3,4}).
// Each warp stages one 16-row x 8-block (256-col) planar tile into bank-conflict-free SMEM (stride 68 uint32 = 272 B:
// 64 words int8 weights + 4 words fp16 scales) via 100% coalesced 16-byte cp.async.cg loads, then multiplies all NT x 8
// token columns via mma.m16n8k16. HILO=true computes f16 + f16-residual (~21-bit mantissa precision; approximate
// vs FP32 scalar FMA) with per-token 32-element dynamic rescaling when |x| > 32768 so large finite FP32 values never
// saturate or overflow FP16 and NaN propagates cleanly.
template <int NW, bool HILO, int MINB, int NT>
static __global__ void __launch_bounds__(32 * NW, MINB)
k_q8p_tc_wide(
        const char  * __restrict__ vx,
        const int64_t              srow,
        const float * __restrict__ x,
        const int64_t              sx,
        float       * __restrict__ dst,
        const int64_t              sd,
        const int                  nrows,
        const int                  nb,
        const int                  T) {
#ifdef AMPERE_MMA_AVAILABLE
    extern __shared__ __align__(16) uint32_t sw[];

    const int lane = (int) (threadIdx.x & 31);
    const int w    = (int) (threadIdx.x >> 5);
    const int gid  = lane >> 2;
    const int tig  = lane & 3;

    const int row_base = (int) blockIdx.x * 16;
    const int r0 = row_base + gid;
    const int r1 = r0 + 8;
    const int rmax = nrows - 1 - row_base;
    const int nch = nb >> 3; // nb / 8 (each chunk = 8 blocks = 256 cols)
    const size_t d_off = (size_t) nb * QK8_0;

    bool colok[NT];
    const float * xc[NT];
#pragma unroll
    for (int tt = 0; tt < NT; ++tt) {
        const int c = 8 * tt + gid;
        colok[tt] = (c < T);
        xc[tt] = x + (int64_t) (colok[tt] ? c : 0) * sx + 4 * tig;
    }

    uint32_t * const S = sw + w * 16 * 68;

    float acc[NT][4];
#pragma unroll
    for (int tt = 0; tt < NT; ++tt) {
        acc[tt][0] = acc[tt][1] = acc[tt][2] = acc[tt][3] = 0.0f;
    }

    for (int ch = w; ch < nch; ch += NW) {
        const size_t q_byte_off = (size_t) ch * 256u;
        const size_t d_byte_off = d_off + (size_t) ch * 16u;
        // 16 rows x 17 16-byte chunks = 272 cp.async.cg loads (16 chunks of weights + 1 chunk of 8 fp16 scales)
#pragma unroll
        for (int it = 0; it < 9; ++it) {
            const int idx = it * 32 + lane;
            if (idx < 272) {
                const int r   = idx / 17;
                const int c16 = idx - r * 17;
                const int rc  = r < rmax ? r : rmax;
                const char * g = vx + (int64_t) (row_base + rc) * srow +
                                 (c16 < 16 ? (q_byte_off + (size_t) c16 * 16u) : d_byte_off);
                q8tc_cp16(&S[r * 68 + c16 * 4], g);
            }
        }
        asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 0;");
        __syncwarp();

        const uint32_t * const S0 = S + gid * 68;
        const uint32_t * const S1 = S + (gid + 8) * 68;
        const half * const D0 = (const half *) (S0 + 64);
        const half * const D1 = (const half *) (S1 + 64);

#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int ib = ch * 8 + b;
            const float d0 = __half2float(D0[b]);
            const float d1 = __half2float(D1[b]);

            const uint32_t w0_0 = S0[b * 8 + tig];
            const uint32_t w1_0 = S1[b * 8 + tig];
            const uint32_t w0_1 = S0[b * 8 + 4 + tig];
            const uint32_t w1_1 = S1[b * 8 + 4 + tig];

            uint32_t a0_0, a2_0, a1_0, a3_0;
            q8tc_i8_f16(w0_0, a0_0, a2_0);
            q8tc_i8_f16(w1_0, a1_0, a3_0);

            uint32_t a0_1, a2_1, a1_1, a3_1;
            q8tc_i8_f16(w0_1, a0_1, a2_1);
            q8tc_i8_f16(w1_1, a1_1, a3_1);

#pragma unroll
            for (int tt = 0; tt < NT; ++tt) {
                float p[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                float4 xv0 = colok[tt] ? __ldg((const float4 *) (xc[tt] + ib * QK8_0))      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 xv1 = colok[tt] ? __ldg((const float4 *) (xc[tt] + ib * QK8_0 + 16)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

                // Per-token 32-element dynamic scaling when |x| > 32768 (4 lanes tig=0..3 hold one token's 32 floats).
                float amax = fmaxf(fmaxf(fabsf(xv0.x), fabsf(xv0.y)), fmaxf(fabsf(xv0.z), fabsf(xv0.w)));
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(xv1.x), fabsf(xv1.y)), fmaxf(fabsf(xv1.z), fabsf(xv1.w))));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                float scale = 1.0f;
                if (amax > 32768.0f && isfinite(amax)) {
                    const float inv = 32768.0f / amax;
                    scale = amax * (1.0f / 32768.0f);
                    xv0.x *= inv; xv0.y *= inv; xv0.z *= inv; xv0.w *= inv;
                    xv1.x *= inv; xv1.y *= inv; xv1.z *= inv; xv1.w *= inv;
                }

                // Step 0 (k = 0..15)
                {
                    const uint32_t b0 = q8tc_h2(xv0.x, xv0.y);
                    const uint32_t b1 = q8tc_h2(xv0.z, xv0.w);
                    q8tc_mma16(p, a0_0, a1_0, a2_0, a3_0, b0, b1);
                    if constexpr (HILO) {
                        const float2 f0 = __half22float2(*(const half2 *) &b0);
                        const float2 f1 = __half22float2(*(const half2 *) &b1);
                        const uint32_t r0h = q8tc_h2(xv0.x - f0.x, xv0.y - f0.y);
                        const uint32_t r1h = q8tc_h2(xv0.z - f1.x, xv0.w - f1.y);
                        q8tc_mma16(p, a0_0, a1_0, a2_0, a3_0, r0h, r1h);
                    }
                }
                // Step 1 (k = 16..31)
                {
                    const uint32_t b0 = q8tc_h2(xv1.x, xv1.y);
                    const uint32_t b1 = q8tc_h2(xv1.z, xv1.w);
                    q8tc_mma16(p, a0_1, a1_1, a2_1, a3_1, b0, b1);
                    if constexpr (HILO) {
                        const float2 f0 = __half22float2(*(const half2 *) &b0);
                        const float2 f1 = __half22float2(*(const half2 *) &b1);
                        const uint32_t r0h = q8tc_h2(xv1.x - f0.x, xv1.y - f0.y);
                        const uint32_t r1h = q8tc_h2(xv1.z - f1.x, xv1.w - f1.y);
                        q8tc_mma16(p, a0_1, a1_1, a2_1, a3_1, r0h, r1h);
                    }
                }
                const float sc0 = __shfl_sync(0xffffffffu, scale, (2 * tig) * 4);
                const float sc1 = __shfl_sync(0xffffffffu, scale, (2 * tig + 1) * 4);
                acc[tt][0] = __fmaf_rn(d0 * sc0, p[0], acc[tt][0]);
                acc[tt][1] = __fmaf_rn(d0 * sc1, p[1], acc[tt][1]);
                acc[tt][2] = __fmaf_rn(d1 * sc0, p[2], acc[tt][2]);
                acc[tt][3] = __fmaf_rn(d1 * sc1, p[3], acc[tt][3]);
            }
        }
        __syncwarp();
    }

    if constexpr (NW > 1) {
        __syncthreads();
        float * const red = (float *) sw;
        if (w > 0) {
#pragma unroll
            for (int tt = 0; tt < NT; ++tt) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    red[(w * 32 + lane) * 4 * NT + 4 * tt + i] = acc[tt][i];
                }
            }
        }
        __syncthreads();
        if (w != 0) {
            return;
        }
#pragma unroll
        for (int v = 1; v < NW; ++v) {
#pragma unroll
            for (int tt = 0; tt < NT; ++tt) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[tt][i] += red[(v * 32 + lane) * 4 * NT + 4 * tt + i];
                }
            }
        }
    }

#pragma unroll
    for (int tt = 0; tt < NT; ++tt) {
        const int c0 = 8 * tt + 2 * tig;
        const int c1 = c0 + 1;
        if (r0 < nrows) {
            if (c0 < T) dst[(int64_t) c0 * sd + r0] = acc[tt][0];
            if (c1 < T) dst[(int64_t) c1 * sd + r0] = acc[tt][1];
        }
        if (r1 < nrows) {
            if (c0 < T) dst[(int64_t) c0 * sd + r1] = acc[tt][2];
            if (c1 < T) dst[(int64_t) c1 * sd + r1] = acc[tt][3];
        }
    }
#else
    GGML_UNUSED_VARS(vx, srow, x, sx, dst, sd, nrows, nb, T);
    NO_DEVICE_CODE;
#endif
}

template <int NW, bool HILO, int MINB>
static void launch_tc_wide(
        const char * vx, int64_t srow, const float * x, int64_t sx,
        float * dst, int64_t sd, int nrows, int nb, int T, cudaStream_t stream) {
    const dim3 grid((unsigned) ((nrows + 15) / 16));
    const size_t sm = (size_t) NW * 16u * 68u * sizeof(uint32_t);
    switch ((T + 7) / 8) {
        case 2: k_q8p_tc_wide<NW, HILO, MINB, 2><<<grid, 32 * NW, sm, stream>>>(vx, srow, x, sx, dst, sd, nrows, nb, T); break;
        case 3: k_q8p_tc_wide<NW, HILO, MINB, 3><<<grid, 32 * NW, sm, stream>>>(vx, srow, x, sx, dst, sd, nrows, nb, T); break;
        case 4: k_q8p_tc_wide<NW, HILO, MINB, 4><<<grid, 32 * NW, sm, stream>>>(vx, srow, x, sx, dst, sd, nrows, nb, T); break;
        default: GGML_ABORT("q8p_wide: unexpected T=%d", T);
    }
}

} // namespace q8p_wide

bool ggml_cuda_q8p_wide_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    const int mode = q8p_wide_mode();
    const int q8a16_max = ggml_cuda_q8a16_max_t();
    if (mode == 0 || q8a16_max <= 0 || !ggml_cuda_q8a16_enabled() || !ggml_cuda_q8p_is_planar(src0)) {
        return false;
    }
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || warp_size != 32) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t T = src1->ne[1];
    if (T < 9 || T > 32 || K <= 0 || (K % (8 * QK8_0)) != 0 || M <= 0 || M > INT_MAX) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 ||
            src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            src1->ne[0] != K || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            dst->ne[0] != M || dst->ne[1] != T || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
            src1->nb[1] % 16 != 0 || dst->nb[1] % sizeof(float) != 0 ||
            ((uintptr_t) src1->data) % 16 != 0) {
        return false;
    }

    const int     nb     = (int) (K / QK8_0);
    const char  * vx     = (const char *) src0->data;
    const int64_t srow   = (int64_t) src0->nb[1];
    const float * x      = (const float *) src1->data;
    const int64_t sx     = (int64_t) (src1->nb[1] / sizeof(float));
    float       * d      = (float *) dst->data;
    const int64_t sd     = (int64_t) (dst->nb[1] / sizeof(float));
    cudaStream_t  stream = ctx.stream();

    const bool use_tc = (mode == 1 || mode == 2) && ampere_mma_available(cc);
    static std::atomic<int> logged{-1};
    if (ggml_log_once(logged)) {
        GGML_LOG_INFO("[Q8P-WIDE] planar Q8_0 wide decode active (path=%s, T=%d, M=%lld, K=%lld)\n",
                      use_tc ? (mode == 1 ? "tc-hilo" : "tc-fp16") : "scalar-slices", (int) T, (long long) M, (long long) K);
    }

    if (use_tc) {
        const bool hilo = (mode == 1);
        const bool few  = (nb / 8) <= 9; // K <= 2304 -> 3 warps, 4 CTAs/SM; else 6 warps, 2 CTAs/SM (matches q8tc-wide)
        if (hilo) {
            few ? q8p_wide::launch_tc_wide<3, true, 4>(vx, srow, x, sx, d, sd, (int) M, nb, (int) T, stream)
                : q8p_wide::launch_tc_wide<6, true, 2>(vx, srow, x, sx, d, sd, (int) M, nb, (int) T, stream);
        } else {
            few ? q8p_wide::launch_tc_wide<3, false, 4>(vx, srow, x, sx, d, sd, (int) M, nb, (int) T, stream)
                : q8p_wide::launch_tc_wide<6, false, 2>(vx, srow, x, sx, d, sd, (int) M, nb, (int) T, stream);
        }
        CUDA_CHECK(cudaGetLastError());
        ggml_cuda_q8p_note_decode_launch();
        return true;
    }

    // Mode 3 (or non-Ampere fallback): balanced <= min(8, q8a16_max)-column slices through spill-free k_q8p_mmv.
    const int cap = (q8a16_max < 8) ? q8a16_max : 8;
    const int n_slices = ((int) T + cap - 1) / cap;
    int t0 = 0;
    for (int s = 0; s < n_slices; ++s) {
        const int rem  = (int) T - t0;
        const int left = n_slices - s;
        const int tc   = (rem + left - 1) / left;
        q8a16_args a{};
        a.n        = 1;
        a.vx[0]    = vx;
        a.x[0]     = x + (int64_t) t0 * sx;
        a.dst[0]   = d + (int64_t) t0 * sd;
        a.srow[0]  = srow;
        a.nrows[0] = (int) M;
        a.sx[0]    = sx;
        a.sd[0]    = sd;
        if (!ggml_cuda_q8p_launch_a16(a, tc, nb, stream)) {
            return false;
        }
        t0 += tc;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#else

bool ggml_cuda_q8p_wide_mul_mat(
        ggml_backend_cuda_context &,
        const ggml_tensor *,
        const ggml_tensor *,
        ggml_tensor *) {
    return false;
}

#endif
