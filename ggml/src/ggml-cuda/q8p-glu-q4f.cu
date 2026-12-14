// [Q4F-Q8P-GLU] Opt-in Ampere 0-ULP bit-exact fused planar Q8_0 gate + up + SwiGLU kernel for T = 2..8
// (GGML_CUDA_Q4F_Q8P_GLU=1, default off).
// Eliminates separate up-projection and GGML_OP_GLU launches across Qwen4 shared experts (T=2..8) while
// preserving the exact k_q8p_mmv per-(row, col) FMA chain, warp reduction, and ggml_cuda_op_silu_single order.

#include "q8p-glu-q4f.cuh"
#include "q8p.cuh"
#include "q8a16.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "q8p-kern.cuh"
#endif

#include <atomic>
#include <climits>
#include <cstdlib>

static std::atomic<int64_t> g_q4f_q8p_glu_count{0};

bool ggml_cuda_q4f_q8p_glu_enabled() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return false;
#else
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_Q4F_Q8P_GLU");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
#endif
}

int64_t ggml_cuda_q4f_q8p_glu_count() {
    return g_q4f_q8p_glu_count.load(std::memory_order_relaxed);
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Fused planar Q8_0 gate + up + SwiGLU kernel: 1 warp per (gate_row, up_row) pair (RW=2 in q8p_step_rows).
// Zero SMEM, zero scratch, zero arrival counters -> safe on both Stream 0 and [VSHX] Stream 1.
template <int T, int NW, int HOIST, int MIN_BLKS>
__launch_bounds__(32 * NW, MIN_BLKS)
static __global__ void k_q4f_q8p_glu(
        const char * __restrict__ vgate, const int64_t srow_g,
        const char * __restrict__ vup,   const int64_t srow_u,
        const float * __restrict__ x,    const int64_t sx,
        float * __restrict__ dst,        const int64_t sd,
        const int nrows, const int nb) {
    static_assert(T >= 2 && T <= Q8A16_MAX_COLS, "batch width");
    static_assert(HOIST == 1 || HOIST == 2, "hoist");

    const int warp = (NW == 1) ? 0 : (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int row  = (int) blockIdx.x * NW + warp;
    if (row >= nrows) {
        return;
    }

    const char * rptr[2] = {
        vgate + (int64_t) row * srow_g,
        vup   + (int64_t) row * srow_u,
    };

    const int b0      = lane >> 2;
    const int iq      = lane & 3;
    const int b0_half = b0 >> 1;
    const int b0_hi   = b0 & 1;

    const float * x_cur = x + (int64_t) b0 * QK8_0 + iq * 8;
    const size_t  d_off = (size_t) nb * QK8_0;
    const int     ni    = nb >> 3;
    const int     ng    = ni >> 3;
    const int     rem   = ni & 7;

    float acc[2][T];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[r][t] = 0.0f;
        }
    }

    if constexpr (HOIST == 2) {
        uint2 w_cur[2];
        w_cur[0] = __ldcg((const uint2 *) rptr[0] + lane);
        w_cur[1] = __ldcg((const uint2 *) rptr[1] + lane);
#pragma unroll 1
        for (int g = 0; g < ng; ++g) {
            uint32_t d_cur[2];
            d_cur[0] = __ldcg((const uint32_t *) (rptr[0] + d_off) + g * 32 + lane);
            d_cur[1] = __ldcg((const uint32_t *) (rptr[1] + d_off) + g * 32 + lane);
            const int i_base = g << 3;
#pragma unroll 1
            for (int s = 0; s < 8; ++s) {
                const int i_next = i_base + s + 1;
                uint2 w_nxt[2];
                w_nxt[0] = (i_next < ni) ? __ldcg((const uint2 *) rptr[0] + i_next * 32 + lane) : w_cur[0];
                w_nxt[1] = (i_next < ni) ? __ldcg((const uint2 *) rptr[1] + i_next * 32 + lane) : w_cur[1];
                float dv[2];
                dv[0] = q8p_shfl_scale(d_cur[0], s, b0_half, b0_hi);
                dv[1] = q8p_shfl_scale(d_cur[1], s, b0_half, b0_hi);
                q8p_step_rows<2, T>(w_cur, dv, x_cur, sx, acc);
                x_cur += 256;
                w_cur[0] = w_nxt[0];
                w_cur[1] = w_nxt[1];
            }
        }
        if (rem > 0) {
            const int d_lim = rem << 2;
            uint32_t d_cur[2];
            d_cur[0] = (lane < d_lim) ? __ldcg((const uint32_t *) (rptr[0] + d_off) + ng * 32 + lane) : 0u;
            d_cur[1] = (lane < d_lim) ? __ldcg((const uint32_t *) (rptr[1] + d_off) + ng * 32 + lane) : 0u;
            const int i_base = ng << 3;
#pragma unroll 1
            for (int s = 0; s < rem; ++s) {
                const int i_next = i_base + s + 1;
                uint2 w_nxt[2];
                w_nxt[0] = (i_next < ni) ? __ldcg((const uint2 *) rptr[0] + i_next * 32 + lane) : w_cur[0];
                w_nxt[1] = (i_next < ni) ? __ldcg((const uint2 *) rptr[1] + i_next * 32 + lane) : w_cur[1];
                float dv[2];
                dv[0] = q8p_shfl_scale(d_cur[0], s, b0_half, b0_hi);
                dv[1] = q8p_shfl_scale(d_cur[1], s, b0_half, b0_hi);
                q8p_step_rows<2, T>(w_cur, dv, x_cur, sx, acc);
                x_cur += 256;
                w_cur[0] = w_nxt[0];
                w_cur[1] = w_nxt[1];
            }
        }
    } else {
#pragma unroll 1
        for (int g = 0; g < ng; ++g) {
            uint32_t d_cur[2];
            d_cur[0] = __ldcg((const uint32_t *) (rptr[0] + d_off) + g * 32 + lane);
            d_cur[1] = __ldcg((const uint32_t *) (rptr[1] + d_off) + g * 32 + lane);
            const int i_base = g << 3;
#pragma unroll 1
            for (int s = 0; s < 8; ++s) {
                uint2 w_cur[2];
                w_cur[0] = __ldcg((const uint2 *) rptr[0] + (i_base + s) * 32 + lane);
                w_cur[1] = __ldcg((const uint2 *) rptr[1] + (i_base + s) * 32 + lane);
                float dv[2];
                dv[0] = q8p_shfl_scale(d_cur[0], s, b0_half, b0_hi);
                dv[1] = q8p_shfl_scale(d_cur[1], s, b0_half, b0_hi);
                q8p_step_rows<2, T>(w_cur, dv, x_cur, sx, acc);
                x_cur += 256;
            }
        }
        if (rem > 0) {
            const int d_lim = rem << 2;
            uint32_t d_cur[2];
            d_cur[0] = (lane < d_lim) ? __ldcg((const uint32_t *) (rptr[0] + d_off) + ng * 32 + lane) : 0u;
            d_cur[1] = (lane < d_lim) ? __ldcg((const uint32_t *) (rptr[1] + d_off) + ng * 32 + lane) : 0u;
            const int i_base = ng << 3;
#pragma unroll 1
            for (int s = 0; s < rem; ++s) {
                uint2 w_cur[2];
                w_cur[0] = __ldcg((const uint2 *) rptr[0] + (i_base + s) * 32 + lane);
                w_cur[1] = __ldcg((const uint2 *) rptr[1] + (i_base + s) * 32 + lane);
                float dv[2];
                dv[0] = q8p_shfl_scale(d_cur[0], s, b0_half, b0_hi);
                dv[1] = q8p_shfl_scale(d_cur[1], s, b0_half, b0_hi);
                q8p_step_rows<2, T>(w_cur, dv, x_cur, sx, acc);
                x_cur += 256;
            }
        }
    }

    float g_out = 0.0f;
    float u_out = 0.0f;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float gs = warp_reduce_sum<32>(acc[0][t]);
        const float us = warp_reduce_sum<32>(acc[1][t]);
        if (lane == t) {
            g_out = gs;
            u_out = us;
        }
    }
    if (lane < T) {
        dst[row + (int64_t) lane * sd] = u_out * ggml_cuda_op_silu_single(g_out);
    }
}

template <int T>
static void q4f_q8p_glu_set_l1_t() {
    auto set_l1 = [](const void * fn) {
        if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1) != cudaSuccess) {
            (void) cudaGetLastError();
        }
    };
    if constexpr (T <= 4) {
        set_l1((const void *) k_q4f_q8p_glu<T, 1, 2, 12>);
        set_l1((const void *) k_q4f_q8p_glu<T, 2, 2, 10>);
    } else if constexpr (T <= 6) {
        set_l1((const void *) k_q4f_q8p_glu<T, 1, 1, 12>);
        set_l1((const void *) k_q4f_q8p_glu<T, 2, 1,  8>);
    } else {
        set_l1((const void *) k_q4f_q8p_glu<T, 1, 1, 10>);
        set_l1((const void *) k_q4f_q8p_glu<T, 2, 1,  8>);
    }
}

static void q4f_q8p_glu_configure_l1(const int dev, cudaStream_t stream) {
    static std::atomic<uint32_t> done_mask{0};
    if (dev < 0 || dev >= 32 || (done_mask.load(std::memory_order_acquire) & (1u << dev)) != 0u) {
        return;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return;
    }
    q4f_q8p_glu_set_l1_t<2>();
    q4f_q8p_glu_set_l1_t<3>();
    q4f_q8p_glu_set_l1_t<4>();
    q4f_q8p_glu_set_l1_t<5>();
    q4f_q8p_glu_set_l1_t<6>();
    q4f_q8p_glu_set_l1_t<7>();
    q4f_q8p_glu_set_l1_t<8>();
    done_mask.fetch_or(1u << dev, std::memory_order_release);
}

template <int T>
static void q4f_q8p_glu_dispatch_t(
        const char * vgate, const int64_t srow_g,
        const char * vup,   const int64_t srow_u,
        const float * x,    const int64_t sx,
        float * dst,        const int64_t sd,
        const int nrows, const int nb, cudaStream_t stream) {
    if (nrows <= 1024) {
        const uint32_t grid = (uint32_t) nrows;
        if constexpr (T <= 4) {
            k_q4f_q8p_glu<T, 1, 2, 12><<<grid, 32, 0, stream>>>(vgate, srow_g, vup, srow_u, x, sx, dst, sd, nrows, nb);
        } else if constexpr (T <= 6) {
            k_q4f_q8p_glu<T, 1, 1, 12><<<grid, 32, 0, stream>>>(vgate, srow_g, vup, srow_u, x, sx, dst, sd, nrows, nb);
        } else {
            k_q4f_q8p_glu<T, 1, 1, 10><<<grid, 32, 0, stream>>>(vgate, srow_g, vup, srow_u, x, sx, dst, sd, nrows, nb);
        }
    } else {
        const uint32_t grid = (uint32_t) ((nrows + 1) / 2);
        if constexpr (T <= 4) {
            k_q4f_q8p_glu<T, 2, 2, 10><<<grid, 64, 0, stream>>>(vgate, srow_g, vup, srow_u, x, sx, dst, sd, nrows, nb);
        } else {
            k_q4f_q8p_glu<T, 2, 1,  8><<<grid, 64, 0, stream>>>(vgate, srow_g, vup, srow_u, x, sx, dst, sd, nrows, nb);
        }
    }
}

bool ggml_cuda_q4f_q8p_glu_launch(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * w_gate,
        const ggml_tensor * w_up,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    if (!ggml_cuda_q4f_q8p_glu_enabled() || !ggml_cuda_q8a16_enabled() ||
            w_gate == nullptr || w_up == nullptr || src1 == nullptr || dst == nullptr) {
        return false;
    }
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || warp_size != 32) {
        return false;
    }
    const int64_t K = w_gate->ne[0];
    const int64_t M = w_gate->ne[1];
    const int64_t T = src1->ne[1];
    const int q8a16_max = ggml_cuda_q8a16_max_t();
    if (q8a16_max <= 0) {
        return false;
    }
    const bool allow_wide = [] {
        if (const char * e = std::getenv("GGML_CUDA_Q8P_WIDE"); e && *e) {
            return std::atoi(e) != 0;
        }
        if (const char * e = std::getenv("GGML_CUDA_Q4_MU_WIDE"); e && *e) {
            return std::atoi(e) != 0;
        }
        return true;
    }();
    const int64_t slice_cap = std::min<int64_t>(8, q8a16_max);
    const int64_t max_t = (allow_wide && slice_cap >= 2) ? 32 : slice_cap;
    if (T < 2 || T > max_t ||
            K <= 0 || (K % (8 * QK8_0)) != 0 || M <= 0 || M > INT_MAX) {
        return false;
    }
    // Reject partitions whose minimum slice width would drop below 2 (e.g. slice_cap == 2 with odd T) before launching any kernel.
    if (T > slice_cap && (T / ((T + slice_cap - 1) / slice_cap)) < 2) {
        return false;
    }
    if (!ggml_cuda_q8p_is_planar(w_gate) || !ggml_cuda_q8p_is_planar(w_up) ||
            w_up->ne[0] != K || w_up->ne[1] != M ||
            w_gate->ne[2] != 1 || w_gate->ne[3] != 1 ||
            w_up->ne[2] != 1 || w_up->ne[3] != 1) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            src1->ne[0] != K || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            src1->nb[0] != sizeof(float) || src1->nb[1] % 16 != 0 ||
            ((uintptr_t) src1->data) % 16 != 0 ||
            dst->ne[0] != M || dst->ne[1] != T || dst->ne[2] != 1 || dst->ne[3] != 1 ||
            dst->nb[0] != sizeof(float) || dst->nb[1] % sizeof(float) != 0) {
        return false;
    }

    const int nb = (int) (K / QK8_0);
    cudaStream_t stream = ctx.stream();
    q4f_q8p_glu_configure_l1(ctx.device, stream);

    static std::atomic<int> logged{-1};
    if (ggml_log_once(logged)) {
        GGML_LOG_INFO("[Q4F-Q8P-GLU] fused planar Q8_0 gate+up+SwiGLU active (T=%d, M=%lld, K=%lld)\n",
                      (int) T, (long long) M, (long long) K);
    }

    const char  * vg = (const char *) w_gate->data;
    const char  * vu = (const char *) w_up->data;
    const float * xp = (const float *) src1->data;
    float       * dp = (float *) dst->data;
    const int64_t sg = (int64_t) w_gate->nb[1];
    const int64_t su = (int64_t) w_up->nb[1];
    const int64_t sx = (int64_t) (src1->nb[1] / sizeof(float));
    const int64_t sd = (int64_t) (dst->nb[1] / sizeof(float));

    auto dispatch_slice = [&](const float * xs, float * ds, int tc) -> bool {
        switch (tc) {
            case 2: q4f_q8p_glu_dispatch_t<2>(vg, sg, vu, su, xs, sx, ds, sd, (int) M, nb, stream); return true;
            case 3: q4f_q8p_glu_dispatch_t<3>(vg, sg, vu, su, xs, sx, ds, sd, (int) M, nb, stream); return true;
            case 4: q4f_q8p_glu_dispatch_t<4>(vg, sg, vu, su, xs, sx, ds, sd, (int) M, nb, stream); return true;
            case 5: q4f_q8p_glu_dispatch_t<5>(vg, sg, vu, su, xs, sx, ds, sd, (int) M, nb, stream); return true;
            case 6: q4f_q8p_glu_dispatch_t<6>(vg, sg, vu, su, xs, sx, ds, sd, (int) M, nb, stream); return true;
            case 7: q4f_q8p_glu_dispatch_t<7>(vg, sg, vu, su, xs, sx, ds, sd, (int) M, nb, stream); return true;
            case 8: q4f_q8p_glu_dispatch_t<8>(vg, sg, vu, su, xs, sx, ds, sd, (int) M, nb, stream); return true;
            default: return false;
        }
    };
    if (T <= slice_cap) {
        if (!dispatch_slice(xp, dp, (int) T)) {
            return false;
        }
    } else {
        // Balanced slices of <= slice_cap columns (e.g. T=10 -> 5+5, T=12 -> 6+6, T=16 -> 8+8); small shared-expert weights stay L2-resident.
        const int cap = (int) slice_cap;
        const int n_slices = ((int) T + cap - 1) / cap;
        int t0 = 0;
        for (int s = 0; s < n_slices; ++s) {
            const int rem = (int) T - t0;
            const int left = n_slices - s;
            const int tc = (rem + left - 1) / left;
            if (!dispatch_slice(xp + (int64_t) t0 * sx, dp + (int64_t) t0 * sd, tc)) {
                return false;
            }
            t0 += tc;
        }
    }
    CUDA_CHECK(cudaGetLastError());
    g_q4f_q8p_glu_count.fetch_add(1, std::memory_order_relaxed);
    return true;
}

#else

bool ggml_cuda_q4f_q8p_glu_launch(
        ggml_backend_cuda_context &,
        const ggml_tensor *,
        const ggml_tensor *,
        const ggml_tensor *,
        ggml_tensor *) {
    return false;
}

#endif
