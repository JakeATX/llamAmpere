// Fused AI+ gate_up MUL_MAT_ID -> SwiGLU -> quantize_act128 epilogue for Ampere (sm_86).
// Opt-in via GGML_CUDA_AI4_SWIGLU_EPI=1 (default off).
// Each CTA owns one 128-row block j in [blk*128, blk*128 + 128) of BOTH the gate half (rows j)
// and the up half (rows j + F) of a merged ffn_gate_up_exps matrix (M = 2*F, F % 128 == 0, F % 256 != 0).
// Dot-product accumulation order matches ai4k::gemm<BN, 3, 4, LAY_AIT4_U2, XSH_IN, true> bit-for-bit;
// epilogue computes ggml_cuda_op_silu_single(gate) * up and calls ai4k::quantize_act128_regs directly,
// writing both the f32 SwiGLU output and the prefill-cache int8 activation for the down GEMM.

#include "ai4-swiglu-epi.cuh"
#include "ai4-kern.cuh"
#include "unary.cuh"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace {

static std::atomic<int64_t> g_ai4_swiglu_epi_count{0};

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// Zeroes Y_glu, xq_out, and xs_out for skipped (out-of-range) expert ids when skip-zero is enabled.
static __global__ void __launch_bounds__(256) k_ai4_swiglu_zero_skipped(
        const char * __restrict__ ids, int64_t nb0, int64_t nb1,
        int n_used, int n_tok, int n_expert, int F,
        float * __restrict__ Y_glu, int8_t * __restrict__ xq_out, float * __restrict__ xs_out) {
    const int n_sc = F / 128;
    for (int t = (int) blockIdx.x; t < n_tok; t += (int) gridDim.x) {
        for (int u = 0; u < n_used; ++u) {
            const int e = *(const int *) (ids + (int64_t) u * nb0 + (int64_t) t * nb1);
            if (e >= 0 && e < n_expert) {
                continue;
            }
            const int64_t pair = (int64_t) t * n_used + u;
            float  * y = Y_glu  + pair * F;
            int8_t * q = xq_out + pair * F;
            float  * s = xs_out + pair * n_sc;
            for (int i = (int) threadIdx.x; i < F; i += (int) blockDim.x) {
                y[i] = 0.0f;
                q[i] = 0;
            }
            for (int i = (int) threadIdx.x; i < n_sc; i += (int) blockDim.x) {
                s[i] = 0.0f;
            }
        }
    }
}

template <int BN, int LAY>
static constexpr __host__ __device__ int swiglu_epi_stage_bytes() {
    return 2 * ai4k::GEMM_SLABS * (ai4k::ch_bytes<LAY>() + ai4k::GSC_BYTES) + BN * ai4k::X_STRIDE + BN * 4;
}

template <int BN, int STAGES, int LAY, int XSH_IN>
static __global__ void __launch_bounds__(256, 1) k_ai4_id_gemm_swiglu_epi(
        const uint8_t * __restrict__ W, const int8_t * __restrict__ Xq, const float * __restrict__ Xs,
        float * __restrict__ Y_glu, int8_t * __restrict__ xq_out, float * __restrict__ xs_out,
        int M, int K, const ai4k::idmap idm) {
    static_assert(LAY == ai4k::LAY_AIT4_U2, "only LAY_AIT4_U2 is instantiated");
    static_assert(BN == 64 || BN == 128, "BN must be 64 or 128");
    static_assert(STAGES >= 2, "need at least 2 pipeline stages");

    constexpr int SLABS       = ai4k::GEMM_SLABS; // 8 gate slabs + 8 up slabs = 16 slabs per CTA
    constexpr int THREADS     = 256;
    constexpr int NTI         = BN / 8;           // 8 (BN=64) or 16 (BN=128)
    constexpr int CHB         = ai4k::ch_bytes<LAY>();
    constexpr int CHP         = CHB / 16;         // 64 16-B chunks per slab
    constexpr int GSC         = ai4k::GSC_BYTES;
    constexpr int XS          = ai4k::X_STRIDE;   // 144 B per activation column
    constexpr int WSB         = 2 * SLABS * (CHB + GSC);
    constexpr int SB          = swiglu_epi_stage_bytes<BN, LAY>();
    constexpr int EPI_COLS    = 64;
    constexpr int SGLU_STRIDE = 132;              // 128 + 4 pad (16-B aligned for float4)
    static_assert(EPI_COLS * SGLU_STRIDE * (int) sizeof(float) <= STAGES * SB, "epilogue smem fits stage buffer");

    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ int srow[BN];
    __shared__ int scol[BN];

    if ((int) blockIdx.y >= idm.hdr[1]) {
        return;
    }

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int mw   = tid >> 5;   // 0..7: each warp owns gate slab (g_slab0 + mw) and up slab (u_slab0 + mw)
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3

    const int F       = M >> 1;
    const int nslab_f = F >> 4;
    const int blk     = blockIdx.x;
    const int g_slab0 = blk * SLABS;
    const int u_slab0 = nslab_f + g_slab0;
    const int nk      = K / RQ4_CHUNK;
    const int XSN     = K >> (7 + XSH_IN);
    const int64_t sbytes = ai4k::slab_bytes_l<LAY>(K);

    const int a       = idm.tiles[2 * blockIdx.y];
    const int o       = idm.off[a];
    const int nt_tile = idm.tiles[2 * blockIdx.y + 1];
    W += (int64_t) idm.exps[a] * idm.nb02;
    const int N = min(BN, idm.off[a + 1] - o - nt_tile);

    for (int i = tid; i < BN; i += THREADS) {
        srow[i] = i < N ? idm.rows[o + nt_tile + i] : 0;
        scol[i] = i < N ? idm.cols[o + nt_tile + i] : 0;
    }
    __syncthreads();

    auto load_stage = [&](int kc) {
        uint8_t * st = smem + (kc % STAGES) * SB;
        const int64_t coff = ai4k::chunk_off<LAY>(kc);
        const int64_t soff = ai4k::sc_off<LAY>(kc);

        // 16 slabs (0..7 gate, 8..15 up) x 64 x 16 B = 1024 cp.async16 copies (4 per thread)
        for (int i = tid; i < 2 * SLABS * CHP; i += THREADS) {
            const int s    = i / CHP;
            const int p    = i % CHP;
            const int slab = s < SLABS ? (g_slab0 + s) : (u_slab0 + (s - SLABS));
            const uint8_t * src = W + (int64_t) slab * sbytes + coff + p * 16;
            ai4k::cp_async16(st + s * CHB + p * 16, src, true);
        }

        // 16 scale headers (32 B each) = 32 x 16 B copies (AIT4_U2 block size 5152 is 16-B aligned)
        if (tid < 2 * SLABS * 2) {
            const int s    = tid >> 1;
            const int p    = tid & 1;
            const int slab = s < SLABS ? (g_slab0 + s) : (u_slab0 + (s - SLABS));
            const uint8_t * src = W + (int64_t) slab * sbytes + soff + p * 16;
            ai4k::cp_async16(st + 2 * SLABS * CHB + s * GSC + p * 16, src, true);
        }

        // Shared activation tile [BN][128 B] and scales [BN] reused across both gate and up halves
        uint8_t * sx  = st + WSB;
        float   * sxd = (float *) (sx + BN * XS);
        for (int i = tid; i < BN * 8; i += THREADS) {
            const int c = i >> 3;
            const int p = i & 7;
            const bool ok = c < N;
            const int8_t * src = Xq + (ok ? (int64_t) srow[c] : 0) * K + (int64_t) kc * RQ4_CHUNK + p * 16;
            ai4k::cp_async16(sx + c * XS + p * 16, src, ok);
        }
        for (int i = tid; i < BN; i += THREADS) {
            const bool ok = i < N;
            ai4k::cp_async4(sxd + i, Xs + (ok ? (int64_t) srow[i] : 0) * XSN + (kc >> XSH_IN), ok);
        }
    };

    const ai4k::k5win k5a = ai4k::lay_win<LAY>(g, t & 1);
    const ai4k::k5win k5b = ai4k::lay_win<LAY>(g + 8, t & 1);

    float acc_g[NTI][4];
    float acc_u[NTI][4];
#pragma unroll
    for (int nt = 0; nt < NTI; ++nt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc_g[nt][i] = 0.0f;
            acc_u[nt][i] = 0.0f;
        }
    }

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nk) {
            load_stage(s);
        }
        ai4k::cp_async_commit();
    }

    for (int kc = 0; kc < nk; ++kc) {
        ai4k::cp_async_wait<STAGES - 2>();
        __syncthreads();
        if (kc + STAGES - 1 < nk) {
            load_stage(kc + STAGES - 1);
        }
        ai4k::cp_async_commit();

        const uint8_t  * st   = smem + (kc % STAGES) * SB;
        const uint32_t * tw_g = (const uint32_t *) (st + mw * CHB);
        const uint32_t * tw_u = (const uint32_t *) (st + (SLABS + mw) * CHB);
        const half     * sd_g = (const half *)     (st + 2 * SLABS * CHB + mw * GSC);
        const half     * sd_u = (const half *)     (st + 2 * SLABS * CHB + (SLABS + mw) * GSC);
        const uint8_t  * sx   = st + WSB;
        const float    * sxd  = (const float *) (sx + BN * XS);

        auto run_half = [&](const uint32_t * tw, const half * sd, float (&acc)[NTI][4]) {
            uint32_t a_reg[4][4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                ai4k::a_regs_lay<LAY>(tw, j, g, t, k5a, k5b, a_reg[j]);
            }
            const float d0 = __half2float(sd[g]);
            const float d1 = __half2float(sd[g + 8]);

#pragma unroll
            for (int nb = 0; nb < NTI; nb += 4) {
                if (idm.tail_skip && nb * 8 >= N) {
                    continue;
                }
                int p[4][4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        p[u][i] = 0;
                    }
                }
                uint4 xf[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int c = (nb + u) * 8 + g;
                    xf[u] = *(const uint4 *) (sx + c * XS + (2 * t) * 16);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    ai4k::mma_s8(p[u], a_reg[0], xf[u].x, xf[u].y);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    ai4k::mma_s8(p[u], a_reg[1], xf[u].z, xf[u].w);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int c = (nb + u) * 8 + g;
                    xf[u] = *(const uint4 *) (sx + c * XS + (2 * t + 1) * 16);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    ai4k::mma_s8(p[u], a_reg[2], xf[u].x, xf[u].y);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    ai4k::mma_s8(p[u], a_reg[3], xf[u].z, xf[u].w);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float dx0 = sxd[(nb + u) * 8 + 2 * t + 0];
                    const float dx1 = sxd[(nb + u) * 8 + 2 * t + 1];
                    acc[nb + u][0] += ai4k::magic_i2f(p[u][0]) * (d0 * dx0);
                    acc[nb + u][1] += ai4k::magic_i2f(p[u][1]) * (d0 * dx1);
                    acc[nb + u][2] += ai4k::magic_i2f(p[u][2]) * (d1 * dx0);
                    acc[nb + u][3] += ai4k::magic_i2f(p[u][3]) * (d1 * dx1);
                }
            }
        };

        run_half(tw_g, sd_g, acc_g);
        run_half(tw_u, sd_u, acc_u);
    }

    ai4k::cp_async_wait<0>();
    __syncthreads(); // all warps done reading stage smem; safe to alias smem as s_glu

    float * s_glu = (float *) smem;
    const int r_loc = mw * 16 + g;
    const int hw    = tid >> 4; // 0..15 half-warps
    const int l     = tid & 15; // 0..15 lane within half-warp

#pragma unroll
    for (int c0 = 0; c0 < BN; c0 += EPI_COLS) {
        if (c0 > 0) {
            if (c0 >= N) {
                break; // block-uniform
            }
            __syncthreads();
        }
        const int nt0 = c0 / 8;
#pragma unroll
        for (int nt = 0; nt < EPI_COLS / 8; ++nt) {
            const int c = c0 + nt * 8 + 2 * t;
            if (c < N) {
                s_glu[(c - c0) * SGLU_STRIDE + r_loc]     = ggml_cuda_op_silu_single(acc_g[nt0 + nt][0]) * acc_u[nt0 + nt][0];
                s_glu[(c - c0) * SGLU_STRIDE + r_loc + 8] = ggml_cuda_op_silu_single(acc_g[nt0 + nt][2]) * acc_u[nt0 + nt][2];
            }
            if (c + 1 < N) {
                s_glu[(c + 1 - c0) * SGLU_STRIDE + r_loc]     = ggml_cuda_op_silu_single(acc_g[nt0 + nt][1]) * acc_u[nt0 + nt][1];
                s_glu[(c + 1 - c0) * SGLU_STRIDE + r_loc + 8] = ggml_cuda_op_silu_single(acc_g[nt0 + nt][3]) * acc_u[nt0 + nt][3];
            }
        }
        __syncthreads();

#pragma unroll
        for (int cc = hw; cc < EPI_COLS; cc += 16) {
            const int col   = c0 + cc;
            const bool live = col < N;
            const int tok   = live ? scol[col] : 0;
            float v[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            if (live) {
                const float * sr = s_glu + cc * SGLU_STRIDE + l * 8;
                const float4 u0 = *(const float4 *) sr;
                const float4 u1 = *(const float4 *) (sr + 4);
                v[0] = u0.x; v[1] = u0.y; v[2] = u0.z; v[3] = u0.w;
                v[4] = u1.x; v[5] = u1.y; v[6] = u1.z; v[7] = u1.w;
                float * yr = Y_glu + (int64_t) tok * F + blk * 128 + l * 8;
                *(float4 *) yr       = u0;
                *(float4 *) (yr + 4) = u1;
            }
            ai4k::quantize_act128_regs<false, false, false>(v, live, l, blk, xq_out, xs_out, F, tok);
        }
    }
}

template <int BN, int STAGES, int LAY, int XSH_IN>
static void launch_swiglu_epi_cfg(
        const uint8_t * W, const int8_t * Xq, const float * Xs,
        float * Y_glu, int8_t * xq_out, float * xs_out,
        int M, int K, const ai4k::idmap & idm, int max_tiles, cudaStream_t stream) {
    constexpr int smem = STAGES * swiglu_epi_stage_bytes<BN, LAY>();
    static bool attr_set[64] = {};
    int dev = 0;
    CUDA_CHECK_AI4K(cudaGetDevice(&dev));
    if (!attr_set[dev & 63]) {
        CUDA_CHECK_AI4K(cudaFuncSetAttribute(
                k_ai4_id_gemm_swiglu_epi<BN, STAGES, LAY, XSH_IN>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        attr_set[dev & 63] = true;
    }
    const dim3 grid((M / 2) / 128, max_tiles, 1);
    static const bool report = std::getenv("GGML_CUDA_AI23_RESOURCE") && std::atoi(std::getenv("GGML_CUDA_AI23_RESOURCE"));
    static bool reported[64] = {};
    if (report && !reported[dev & 63]) {
        cudaFuncAttributes attr;
        int blocks = 0, reserved = 0, sm_shared = 0;
        CUDA_CHECK_AI4K(cudaFuncGetAttributes(&attr, k_ai4_id_gemm_swiglu_epi<BN, STAGES, LAY, XSH_IN>));
        CUDA_CHECK_AI4K(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &blocks, k_ai4_id_gemm_swiglu_epi<BN, STAGES, LAY, XSH_IN>, 256, smem));
        CUDA_CHECK_AI4K(cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, dev));
        CUDA_CHECK_AI4K(cudaDeviceGetAttribute(&sm_shared, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
        std::fprintf(stderr,
                "AI4-SWIGLU-EPI resource BN=%d ST=%d LAY=%d XSH_IN=%d REG=%d STATIC_SHARED=%zu DYNAMIC_SHARED=%d RESERVED_SHARED=%d SM_SHARED=%d LOCAL=%zu ACTIVE_BLOCKS=%d GRID=%u,%u,%u\n",
                BN, STAGES, LAY, XSH_IN, attr.numRegs, attr.sharedSizeBytes, smem, reserved, sm_shared,
                attr.localSizeBytes, blocks, grid.x, grid.y, grid.z);
        reported[dev & 63] = true;
    }
    k_ai4_id_gemm_swiglu_epi<BN, STAGES, LAY, XSH_IN><<<grid, 256, smem, stream>>>(
            W, Xq, Xs, Y_glu, xq_out, xs_out, M, K, idm);
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

} // namespace

bool ggml_cuda_ai4_swiglu_epi_enabled() {
    static const bool v = [] {
        const char * e = std::getenv("GGML_CUDA_AI4_SWIGLU_EPI");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return v;
}

int64_t ggml_cuda_ai4_swiglu_epi_count() {
    return g_ai4_swiglu_epi_count.load(std::memory_order_relaxed);
}

bool ggml_cuda_ai4_swiglu_epi_launch(
        int lay, int bn, int xsh_in,
        const uint8_t * W, const int8_t * Xq, const float * Xs,
        float * Y_glu, int8_t * xq_out, float * xs_out,
        int M, int K, const ai4k::idmap & idm, int max_tiles,
        bool zero_skipped, const void * ids_data, int64_t ids_nb0, int64_t ids_nb1,
        int n_used, int n_tok, int n_expert,
        cudaStream_t stream) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(lay); GGML_UNUSED(bn); GGML_UNUSED(xsh_in);
    GGML_UNUSED(W); GGML_UNUSED(Xq); GGML_UNUSED(Xs);
    GGML_UNUSED(Y_glu); GGML_UNUSED(xq_out); GGML_UNUSED(xs_out);
    GGML_UNUSED(M); GGML_UNUSED(K); GGML_UNUSED(idm); GGML_UNUSED(max_tiles);
    GGML_UNUSED(zero_skipped); GGML_UNUSED(ids_data); GGML_UNUSED(ids_nb0); GGML_UNUSED(ids_nb1);
    GGML_UNUSED(n_used); GGML_UNUSED(n_tok); GGML_UNUSED(n_expert); GGML_UNUSED(stream);
    return false;
#else
    if (lay != ai4k::LAY_AIT4_U2 || (bn != 64 && bn != 128) || (xsh_in != 0 && xsh_in != 1)) {
        return false;
    }
    if (zero_skipped && ids_data != nullptr && n_tok > 0) {
        const int blocks = std::min(n_tok, 65535);
        k_ai4_swiglu_zero_skipped<<<blocks, 256, 0, stream>>>(
                (const char *) ids_data, ids_nb0, ids_nb1,
                n_used, n_tok, n_expert, M / 2, Y_glu, xq_out, xs_out);
    }
    if (bn == 128) {
        if (xsh_in) {
            launch_swiglu_epi_cfg<128, 2, ai4k::LAY_AIT4_U2, 1>(W, Xq, Xs, Y_glu, xq_out, xs_out, M, K, idm, max_tiles, stream);
        } else {
            launch_swiglu_epi_cfg<128, 2, ai4k::LAY_AIT4_U2, 0>(W, Xq, Xs, Y_glu, xq_out, xs_out, M, K, idm, max_tiles, stream);
        }
    } else {
        if (xsh_in) {
            launch_swiglu_epi_cfg<64, 3, ai4k::LAY_AIT4_U2, 1>(W, Xq, Xs, Y_glu, xq_out, xs_out, M, K, idm, max_tiles, stream);
        } else {
            launch_swiglu_epi_cfg<64, 3, ai4k::LAY_AIT4_U2, 0>(W, Xq, Xs, Y_glu, xq_out, xs_out, M, K, idm, max_tiles, stream);
        }
    }
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[AI4-SWIGLU-EPI] ENGAGED (layout AIT4_U2, M %d, K %d, tokens %d)\n", M, K, n_tok);
    }
    g_ai4_swiglu_epi_count.fetch_add(1, std::memory_order_relaxed);
    return true;
#endif
}
