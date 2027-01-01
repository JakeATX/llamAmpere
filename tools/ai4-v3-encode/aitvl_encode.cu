// =================================================================================================
// Ampere CUDA Encoders for Vernier Low-Bit Formats:
//   - AIT175V      : backward-stepping linear beam / exact Viterbi (K%256==0)
//   - AIT2V   (134): backward-stepping linear beam + intra-block reverse-Cholesky LDLQ (K%256==0)
//   - AIT25V  (135): 2-pass exact midpoint-locked Viterbi (L=16, FP16 SMEM cost, R=512 & R=256)
//   - AIT3V   (136): 2-pass midpoint-rolled beam Viterbi (R=512 & R=256)
//   - AIT35V  (137): 2-pass exact midpoint-locked Viterbi (IH4_4b, L=18, scale-invariant cost, R=512 & R=256)
//   - AIT25V2/AIT3V2/AIT35V2: v2 ring encoders (exact S=32768 & pruned beam + exact tail closure)
// All formats consume col_w/H_b (from col_plan), pis, and row_plan->U_O two-sided feedback.
// Independent per-row scales cancel positive opts.row_w[r]; cross-row weighting enters strictly via row_plan->U_O.
// Zero competitor names.
// =================================================================================================

#include "aitvl_encode.h"
#include "aitvl_encode_batch.h"
#include "../../ggml/src/ggml-ai4.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

static void aitvl_enc_rot256_h(const float * src, float * dst) {
    const float nrm = 1.0f / 16.0f;
    for (int i = 0; i < 256; ++i) dst[i] = src[i] * (ai4_sign_neg(i) ? -nrm : nrm);
    ai4_fwht256(dst);
}

static __device__ __forceinline__ uint32_t dev_ait2v_q4(uint32_t st) {
    const uint32_t a  = st * AIT2V_K0;
    const uint32_t r  = __funnelshift_r(a, a, 16);
    const uint32_t b  = r * AIT2V_K1;
    return (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4) & 0x0F0F0F0Fu));
}

static __device__ __forceinline__ uint32_t dev_ait3v_coarse(uint32_t st, int ph) {
    const uint32_t k0 = (ph == 0) ? AIT3V_K0_0 : (ph == 1) ? AIT3V_K0_1 : (ph == 2) ? AIT3V_K0_2 : AIT3V_K0_3;
    const uint32_t k1 = (ph == 0) ? AIT3V_K1_0 : (ph == 1) ? AIT3V_K1_1 : (ph == 2) ? AIT3V_K1_2 : AIT3V_K1_3;
    const uint32_t a = st * k0, b = st * k1;
    return (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4) & 0x0F0F0F0Fu));
}

static bool ait25v2_skip_href() {
    const char * e = std::getenv("AMP_AIT25V2_SKIP_HREF");
    return (e && e[0] != '\0' && std::atoi(e) != 0);
}

static bool aitvl_legacy_fp16_u2() {
    const char * e = std::getenv("AMP_AITVL_LEGACY_FP16_U2");
    return (e && e[0] != '\0' && std::atoi(e) != 0);
}

static bool aitvl_shifted_beam_enabled() {
    const char * e = std::getenv("AMP_AITVL_SHIFTED_BEAM");
    return !(e && e[0] != '\0' && std::atoi(e) == 0);
}

static bool aitvl_intra_ldlq_enabled() {
    const char * e = std::getenv("AMP_AITVL_INTRA_LDLQ");
    return !(e && e[0] != '\0' && std::atoi(e) == 0);
}

// Factor each symmetric PSD B x B block H_blk = L * L^T (lower-triangular L) in double precision.
// Backward stepping (ls = 63 -> 0) evaluates exact:
//   e^T H_blk e = sum_i D_i * (e_i + sum_{j>i} U_{ij} e_j)^2
// where D_i = L_{ii}^2 and U_{ij} = L_{ji} / L_{ii} (j > i).
static void aitvl_build_blk_ldlq(
        const std::vector<float> & h_blocks,
        int n_blk,
        int B,
        std::vector<float> & u_out,
        std::vector<float> & d_out) {
    const size_t bb = (size_t) B * (size_t) B;
    u_out.assign((size_t) n_blk * bb, 0.0f);
    d_out.assign((size_t) n_blk * (size_t) B, 0.0f);
    std::vector<double> L(bb, 0.0);
    for (int blk = 0; blk < n_blk; ++blk) {
        const float * H = h_blocks.data() + (size_t) blk * bb;
        float * U = u_out.data() + (size_t) blk * bb;
        float * D = d_out.data() + (size_t) blk * (size_t) B;
        double d_max = 0.0;
        for (int i = 0; i < B; ++i) d_max = std::max(d_max, (double) H[(size_t) i * B + i]);
        const double eps = 1e-12 * std::max(1.0, d_max);
        std::fill(L.begin(), L.end(), 0.0);
        for (int j = 0; j < B; ++j) {
            double s = (double) H[(size_t) j * B + j];
            const double * Lj = L.data() + (size_t) j * B;
            for (int k = 0; k < j; ++k) s -= Lj[k] * Lj[k];
            if (s > eps) {
                const double ljj = std::sqrt(s);
                L[(size_t) j * B + j] = ljj;
                D[j] = (float) s;
                const double inv = 1.0 / ljj;
                for (int i = j + 1; i < B; ++i) {
                    const double * Li = L.data() + (size_t) i * B;
                    double t = 0.5 * ((double) H[(size_t) i * B + j] + (double) H[(size_t) j * B + i]);
                    for (int k = 0; k < j; ++k) t -= Li[k] * Lj[k];
                    L[(size_t) i * B + j] = t * inv;
                }
            } else {
                D[j] = 0.0f;
            }
        }
        for (int i = 0; i < B; ++i) {
            const double lii = L[(size_t) i * B + i];
            if (lii <= 0.0) continue;
            const double inv = 1.0 / lii;
            U[(size_t) i * B + i] = 1.0f;
            for (int j = i + 1; j < B; ++j) {
                U[(size_t) i * B + j] = (float) (L[(size_t) j * B + i] * inv);
            }
        }
    }
}

static bool aitvl_par_enc_enabled() {
    const char * e = std::getenv("AMP_AITVL_PAR_ENC");
    return !(e && e[0] != '\0' && std::atoi(e) == 0);
}

static bool aitvl_v2_exact_enabled() {
    const char * e = std::getenv("AMP_AITVL_V2_EXACT");
    return (e && e[0] != '\0' && std::atoi(e) != 0);
}

static bool aitvl_v2_legacy_steer_enabled() {
    const char * e = std::getenv("AMP_AITVL_V2_LEGACY_STEER");
    return (e && e[0] != '\0' && std::atoi(e) != 0);
}

static int aitvl_v2_beam_width() {
    // Default 0 = exact S=32768 (k_aitv2_enc_tb_fast); {256, 512, 1024} opts into pruned beam search.
    const char * e = std::getenv("AMP_AITVL_V2_BEAM");
    if (e && e[0] != '\0') {
        const int v = std::atoi(e);
        if (v <= 0)    return 0;
        if (v <= 256)  return 256;
        if (v <= 512)  return 512;
        return 1024;
    }
    return 0;
}

static int aitvl_v2_p1_half(int ring_k) {
    const int half_max = ring_k / 4; // 128 for R=512, 64 for R=256
    const char * e = std::getenv("AMP_AITVL_V2_P1");
    if (e && e[0] != '\0') {
        const int v = std::atoi(e);
        if (v >= 128) return half_max;
        if (v >= 64)  return std::min(64, half_max);
        if (v >= 32)  return std::min(32, half_max);
    }
    // Default: symmetric 64+64 (R=512) / 32+32 (R=256) -> < 0.32% dMSE vs full 128+128.
    return std::min(64, half_max);
}

static int aitvl_v2_coop_g_req() {
    const char * e = std::getenv("AMP_AITVL_V2_COOP_G");
    if (!e || e[0] == '\0') return 0;
    const int v = std::atoi(e);
    if (v == 1 || v == 4 || v == 8 || v == 16) return v;
    return 0;
}

static bool aitvl_enc_ctx_enabled() {
    const char * e = std::getenv("AMP_ENC_CTX");
    return !(e && e[0] != '\0' && std::atoi(e) == 0);
}

static bool aitvl_gpu_rot_enabled() {
    const char * e = std::getenv("AMP_ENC_GPU_ROT");
    return (e && e[0] != '\0' && std::atoi(e) != 0);
}

static bool aitvl_refine_exit_enabled() {
    const char * e = std::getenv("AMP_ENC_REFINE_EXIT");
    return !(e && e[0] != '\0' && std::atoi(e) == 0);
}

static size_t aitvl_plan_cache_budget_bytes(int dev) {
    const char * e = std::getenv("AMP_ENC_PLAN_CACHE_MB");
    if (e && e[0] != '\0') {
        const long long mb = std::atoll(e);
        if (mb <= 0) return 0u;
        return (size_t) mb * 1024u * 1024u;
    }
    size_t free_b = 0, total_b = 0;
    if (dev >= 0 && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) {
        return std::min<size_t>(4096ULL << 20, total_b / 4u);
    }
    return 1024ULL << 20;
}

static int aitvl_get_sm_count() {
    int dev = 0, sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        sms <= 0) {
        return 1;
    }
    return sms;
}

// -------------------------------------------------------------------------------------------------
// 1. AIT2V GPU Backward-Stepping Linear Beam Encoder (per-row, exact K/4 steps, col_w curvature!)
// -------------------------------------------------------------------------------------------------
static __device__ __forceinline__ size_t aitvl_exp_off(int row_abs, int exp_rows, int stride) {
    return (exp_rows > 0 && stride > 0) ? ((size_t) (row_abs / exp_rows) * (size_t) stride) : 0u;
}

template <int M_BEAM, int T_PER_P, int ITERS_THR>
__global__ void k_ait2v_enc_beam(
        const float * __restrict__ x_rot,   // [M, K]
        const float * __restrict__ col_w,   // [K] (nullable)
        const float * __restrict__ d_in,    // [M]
        uint8_t     * __restrict__ w_out,   // packed GGUF slabs
        int M, int K,
        uint16_t    * __restrict__ bp_par,  // [M, n_steps, M_BEAM]
        uint8_t     * __restrict__ bp_b,    // [M, n_steps, M_BEAM]
        int row_base = 0, int exp_rows = 0, int cw_stride = 0) {
    constexpr int NC = M_BEAM * T_PER_P;
    constexpr int BLOCK = 256;
    extern __shared__ uint8_t dyn_smem[];
    uint32_t * st_cur  = reinterpret_cast<uint32_t *>(dyn_smem);
    uint32_t * st_nxt  = st_cur + M_BEAM;
    float    * co_cur  = reinterpret_cast<float *>(st_nxt + M_BEAM);
    float    * co_nxt  = co_cur + M_BEAM;
    float    * cand_c  = co_nxt + M_BEAM;
    uint32_t * cand_st = reinterpret_cast<uint32_t *>(cand_c + NC);
    uint16_t * cand_p  = reinterpret_cast<uint16_t *>(cand_st + NC);
    uint8_t  * cand_b  = reinterpret_cast<uint8_t *>(cand_p + NC);
    __shared__ float s_mn[8], s_mx[8], thr_lo, thr_hi;
    __shared__ int   s_cnt, s_out;

    const int row = blockIdx.x;
    if (row >= M) return;
    if (col_w) col_w += aitvl_exp_off(row_base + row, exp_rows, cw_stride);
    const int n_steps = K >> 2;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float d_cur = d_in[row];
    const int slab = row >> 4, r_loc = row & 15;
    const size_t pay_b  = (size_t) 16 * (size_t) n_steps;
    const size_t slab_b = pay_b + 96u;
    uint8_t  * slab_ptr = w_out + (size_t) slab * slab_b;
    uint8_t  * wr       = slab_ptr + (size_t) r_loc * (size_t) n_steps;
    uint32_t * tails    = reinterpret_cast<uint32_t *>(slab_ptr + pay_b);
    half     * d_out    = reinterpret_cast<half     *>(slab_ptr + pay_b + 64u);

    if (d_cur <= 0.0f) {
        for (int i = tid; i < n_steps; i += BLOCK) wr[i] = 0u;
        if (tid == 0) { tails[r_loc] = 0u; d_out[r_loc] = __float2half(0.0f); }
        return;
    }
    const float inv_s = 1.0f / d_cur;
    const float * xr  = x_rot + (size_t) row * (size_t) K;
    uint16_t * bp_p   = bp_par + (size_t) row * (size_t) n_steps * M_BEAM;
    uint8_t  * bp_by  = bp_b   + (size_t) row * (size_t) n_steps * M_BEAM;

    for (int i = tid; i < M_BEAM; i += BLOCK) {
        st_cur[i] = (uint32_t) i * 0x01010101u;
        co_cur[i] = (i == 0) ? 0.0f : 1e-4f * i;
    }
    __syncthreads();

    for (int t = 0; t < n_steps; ++t) {
        const int s = n_steps - 1 - t;
        const float t0 = xr[s * 4 + 0] * inv_s, t1 = xr[s * 4 + 1] * inv_s;
        const float t2 = xr[s * 4 + 2] * inv_s, t3 = xr[s * 4 + 3] * inv_s;
        const float w0 = col_w ? col_w[s * 4 + 0] : 1.0f;
        const float w1 = col_w ? col_w[s * 4 + 1] : 1.0f;
        const float w2 = col_w ? col_w[s * 4 + 2] : 1.0f;
        const float w3 = col_w ? col_w[s * 4 + 3] : 1.0f;
        const float base_c = co_cur[0];

        for (int p = tid; p < M_BEAM; p += BLOCK) {
            const uint32_t ps_sh = st_cur[p] << 8;
            const float pc = co_cur[p] - base_c;
            float bc0 = 1e30f, bc1 = 1e30f, bc2 = 1e30f, bc3 = 1e30f;
            uint32_t bs0 = 0u, bs1 = 0u, bs2 = 0u, bs3 = 0u;
            uint8_t  bb0 = 0u, bb1 = 0u, bb2 = 0u, bb3 = 0u;
            for (uint32_t b = 0; b < 256; ++b) {
                const uint32_t nst = ps_sh | b;
                const uint32_t q   = dev_ait2v_q4(nst);
                const float d0 = t0 - ((float) ( q        & 0xFFu) - AIT2V_CENTRE);
                const float d1 = t1 - ((float) ((q >>  8) & 0xFFu) - AIT2V_CENTRE);
                const float d2 = t2 - ((float) ((q >> 16) & 0xFFu) - AIT2V_CENTRE);
                const float d3 = t3 - ((float) ((q >> 24) & 0xFFu) - AIT2V_CENTRE);
                const float c  = fmaf(w3 * d3, d3, fmaf(w2 * d2, d2, fmaf(w1 * d1, d1, fmaf(w0 * d0, d0, pc))));
                if (c < bc3) {
                    if (c < bc0) {
                        bc3 = bc2; bs3 = bs2; bb3 = bb2;
                        bc2 = bc1; bs2 = bs1; bb2 = bb1;
                        bc1 = bc0; bs1 = bs0; bb1 = bb0;
                        bc0 = c;   bs0 = nst; bb0 = (uint8_t) b;
                    } else if (c < bc1) {
                        bc3 = bc2; bs3 = bs2; bb3 = bb2;
                        bc2 = bc1; bs2 = bs1; bb2 = bb1;
                        bc1 = c;   bs1 = nst; bb1 = (uint8_t) b;
                    } else if (c < bc2) {
                        bc3 = bc2; bs3 = bs2; bb3 = bb2;
                        bc2 = c;   bs2 = nst; bb2 = (uint8_t) b;
                    } else {
                        bc3 = c;   bs3 = nst; bb3 = (uint8_t) b;
                    }
                }
            }
            const int idx0 = p * 4;
            cand_c[idx0 + 0] = bc0; cand_st[idx0 + 0] = bs0; cand_p[idx0 + 0] = (uint16_t) p; cand_b[idx0 + 0] = bb0;
            cand_c[idx0 + 1] = bc1; cand_st[idx0 + 1] = bs1; cand_p[idx0 + 1] = (uint16_t) p; cand_b[idx0 + 1] = bb1;
            cand_c[idx0 + 2] = bc2; cand_st[idx0 + 2] = bs2; cand_p[idx0 + 2] = (uint16_t) p; cand_b[idx0 + 2] = bb2;
            cand_c[idx0 + 3] = bc3; cand_st[idx0 + 3] = bs3; cand_p[idx0 + 3] = (uint16_t) p; cand_b[idx0 + 3] = bb3;
        }
        __syncthreads();

        float lmn = 1e30f, lmx = -1e30f;
        for (int i = tid; i < NC; i += BLOCK) { const float v = cand_c[i]; lmn = fminf(lmn, v); lmx = fmaxf(lmx, v); }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            lmn = fminf(lmn, __shfl_xor_sync(0xFFFFFFFFu, lmn, d));
            lmx = fmaxf(lmx, __shfl_xor_sync(0xFFFFFFFFu, lmx, d));
        }
        if (lane == 0) { s_mn[warp] = lmn; s_mx[warp] = lmx; }
        __syncthreads();
        if (tid == 0) {
            float mn = s_mn[0], mx = s_mx[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) { mn = fminf(mn, s_mn[w]); mx = fmaxf(mx, s_mx[w]); }
            thr_lo = mn; thr_hi = mx;
        }
        __syncthreads();
        for (int it = 0; it < ITERS_THR; ++it) {
            if (tid == 0) s_cnt = 0;
            __syncthreads();
            const float mid = 0.5f * (thr_lo + thr_hi);
            int lc = 0;
            for (int i = tid; i < NC; i += BLOCK) lc += (cand_c[i] <= mid);
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) lc += __shfl_xor_sync(0xFFFFFFFFu, lc, d);
            if (lane == 0 && lc) atomicAdd(&s_cnt, lc);
            __syncthreads();
            if (tid == 0) { if (s_cnt >= M_BEAM) thr_hi = mid; else thr_lo = mid; }
            __syncthreads();
        }
        if (tid == 0) s_out = 0;
        __syncthreads();
        const float cut = thr_hi;
        for (int i = tid; i < NC; i += BLOCK) {
            if (cand_c[i] < cut) {
                const int pos = atomicAdd(&s_out, 1);
                if (pos < M_BEAM) {
                    st_nxt[pos] = cand_st[i]; co_nxt[pos] = cand_c[i];
                    bp_p[t * M_BEAM + pos] = cand_p[i]; bp_by[t * M_BEAM + pos] = cand_b[i];
                }
            }
        }
        __syncthreads();
        if (s_out < M_BEAM) {
            for (int i = tid; i < NC; i += BLOCK) {
                if (cand_c[i] == cut) {
                    const int pos = atomicAdd(&s_out, 1);
                    if (pos < M_BEAM) {
                        st_nxt[pos] = cand_st[i]; co_nxt[pos] = cand_c[i];
                        bp_p[t * M_BEAM + pos] = cand_p[i]; bp_by[t * M_BEAM + pos] = cand_b[i];
                    }
                }
            }
            __syncthreads();
        }
        for (int i = tid; i < M_BEAM; i += BLOCK) { st_cur[i] = st_nxt[i]; co_cur[i] = co_nxt[i]; }
        __syncthreads();
    }

    if (tid == 0) {
        int best = 0; float bc = co_cur[0];
        for (int i = 1; i < M_BEAM; ++i) if (co_cur[i] < bc) { bc = co_cur[i]; best = i; }
        int cur = best;
        for (int t = n_steps - 1; t >= 0; --t) {
            wr[n_steps - 1 - t] = bp_by[t * M_BEAM + cur];
            cur = bp_p[t * M_BEAM + cur];
        }
        // cur now holds initial beam slot; st_init = cur * 0x01010101u -> low 3 bytes = tail overlap!
        tails[r_loc] = ((uint32_t) cur * 0x01010101u) & 0x00FFFFFFu;

        // Weighted optimal FP16 row-scale refit directly on GPU
        double num = 0.0, den = 0.0;
        const uint32_t tl = tails[r_loc];
        const uint8_t tb[3] = { (uint8_t) (tl & 0xFFu), (uint8_t) ((tl >> 8) & 0xFFu), (uint8_t) ((tl >> 16) & 0xFFu) };
        for (int s = 0; s < n_steps; ++s) {
            const uint32_t b0 = wr[s];
            const uint32_t b1 = (s + 1 < n_steps) ? wr[s + 1] : tb[s + 1 - n_steps];
            const uint32_t b2 = (s + 2 < n_steps) ? wr[s + 2] : tb[s + 2 - n_steps];
            const uint32_t b3 = (s + 3 < n_steps) ? wr[s + 3] : tb[s + 3 - n_steps];
            const uint32_t q  = dev_ait2v_q4(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            for (int j = 0; j < 4; ++j) {
                const double qf = (double) ((q >> (8 * j)) & 0xFFu) - (double) AIT2V_CENTRE;
                const double w  = col_w ? (double) col_w[4 * s + j] : 1.0;
                num += w * qf * (double) xr[4 * s + j];
                den += w * qf * qf;
            }
        }
        const float df = (den > 1e-18 && num > 0.0) ? (float) (num / den) : d_cur;
        half dh = __float2half(df);
        const uint16_t bits = __half_as_ushort(dh);
        if ((bits & 0x7C00u) == 0x7C00u || __half2float(dh) <= 0.0f) dh = __float2half(d_cur);
        d_out[r_loc] = dh;
    }
}

// Zero-seam cooperative multi-CTA AIT2V backward-stepping beam encoder.
// Splits M_BEAM parent expansions across G resident CTAs per row (G in {1, 4, 8, 16}),
// chosen dynamically from cudaDevAttrMultiProcessorCount and occupancy so every CTA in
// the launch is guaranteed simultaneously resident (zero deadlock risk).
// Only 2 per-row L2 barriers per step; deterministic __ballot_sync prefix-sum emission;
// parallel 256-thread FP64 row-scale refit; ZERO seams and 0.000% dMSE vs serial beam.
static __device__ __forceinline__ void ait2v_row_barrier(
        uint32_t * g_bar_cnt, uint32_t * g_bar_gen, int row, int G, uint32_t & local_gen) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t my_gen = local_gen;
        uint32_t * cp = &g_bar_cnt[row];
        uint32_t * gp = &g_bar_gen[row];
        uint32_t arrived = 0u;
        asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;" : "=r"(arrived) : "l"(cp) : "memory");
        if (arrived == (uint32_t) (G - 1)) {
            asm volatile("st.global.relaxed.gpu.u32 [%0], 0;" :: "l"(cp) : "memory");
            asm volatile("st.global.release.gpu.u32 [%0], %1;" :: "l"(gp), "r"(my_gen + 1u) : "memory");
        } else {
            uint32_t v;
            do {
                asm volatile("ld.global.acquire.gpu.u32 %0, [%1];" : "=r"(v) : "l"(gp) : "memory");
                if (v == my_gen) __nanosleep(64);
            } while (v == my_gen);
        }
    }
    ++local_gen;
    __syncthreads();
#else
    (void) g_bar_cnt; (void) g_bar_gen; (void) row; (void) G; (void) local_gen;
    __syncthreads();
#endif
}

static __device__ __forceinline__ void ait2v_ins4(
        float c, uint32_t st, uint8_t b,
        float & bc0, float & bc1, float & bc2, float & bc3,
        uint32_t & bs0, uint32_t & bs1, uint32_t & bs2, uint32_t & bs3,
        uint8_t & bb0, uint8_t & bb1, uint8_t & bb2, uint8_t & bb3) {
    if (c < bc3 || (c == bc3 && b < bb3)) {
        if (c < bc0 || (c == bc0 && b < bb0)) {
            bc3 = bc2; bs3 = bs2; bb3 = bb2;
            bc2 = bc1; bs2 = bs1; bb2 = bb1;
            bc1 = bc0; bs1 = bs0; bb1 = bb0;
            bc0 = c;   bs0 = st;  bb0 = b;
        } else if (c < bc1 || (c == bc1 && b < bb1)) {
            bc3 = bc2; bs3 = bs2; bb3 = bb2;
            bc2 = bc1; bs2 = bs1; bb2 = bb1;
            bc1 = c;   bs1 = st;  bb1 = b;
        } else if (c < bc2 || (c == bc2 && b < bb2)) {
            bc3 = bc2; bs3 = bs2; bb3 = bb2;
            bc2 = c;   bs2 = st;  bb2 = b;
        } else {
            bc3 = c;   bs3 = st;  bb3 = b;
        }
    }
}

template <int M_BEAM, int T_PER_P, int ITERS_THR, int G>
__global__ void __launch_bounds__(256) k_ait2v_enc_beam_coop(
        const float * __restrict__ x_rot,
        const float * __restrict__ col_w,
        const float * __restrict__ d_in,
        uint8_t     * __restrict__ w_out,
        int M, int K,
        uint16_t    * __restrict__ bp_par,
        uint8_t     * __restrict__ bp_b,
        float       * __restrict__ g_cand_c_all,
        uint32_t    * __restrict__ g_cand_st_all,
        uint16_t    * __restrict__ g_cand_p_all,
        uint8_t     * __restrict__ g_cand_b_all,
        uint32_t    * __restrict__ g_st_cur_all,
        float       * __restrict__ g_co_cur_all,
        uint32_t    * __restrict__ g_bar_cnt,
        uint32_t    * __restrict__ g_bar_gen,
        int row_off) {
    static_assert(G == 1 || G == 4 || G == 8 || G == 16, "G must be 1, 4, 8, or 16");
    static_assert(M_BEAM == 256 && T_PER_P == 4, "specialized for M_BEAM=256, T_PER_P=4");
    constexpr int NC = M_BEAM * T_PER_P; // 1024
    constexpr int BLOCK = 256;
    constexpr int P_PER_CTA = M_BEAM / G;

    const int row = (G == 1) ? blockIdx.x : (blockIdx.x / G);
    const int grp = (G == 1) ? 0 : (blockIdx.x % G);
    if (row >= M) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n_steps = K >> 2;
    const float d_cur = d_in[row];
    const int slab = (row_off + row) >> 4, r_loc = (row_off + row) & 15;
    const size_t pay_b  = (size_t) 16 * (size_t) n_steps;
    const size_t slab_b = pay_b + 96u;
    uint8_t  * slab_ptr = w_out + (size_t) slab * slab_b;
    uint8_t  * wr       = slab_ptr + (size_t) r_loc * (size_t) n_steps;
    uint32_t * tails    = reinterpret_cast<uint32_t *>(slab_ptr + pay_b);
    half     * d_out    = reinterpret_cast<half     *>(slab_ptr + pay_b + 64u);

    // Uniform across all G CTAs of this row -> zero deadlock risk.
    if (d_cur <= 0.0f) {
        if (grp == 0) {
            for (int i = tid; i < n_steps; i += BLOCK) wr[i] = 0u;
            if (tid == 0) { tails[r_loc] = 0u; d_out[r_loc] = __float2half(0.0f); }
        }
        return;
    }

    const float inv_s = 1.0f / d_cur;
    const float * xr  = x_rot + (size_t) row * (size_t) K;
    uint16_t * bp_p   = bp_par + (size_t) row * (size_t) n_steps * M_BEAM;
    uint8_t  * bp_by  = bp_b   + (size_t) row * (size_t) n_steps * M_BEAM;

    float    * g_cand_c  = g_cand_c_all  + (size_t) row * NC;
    uint32_t * g_cand_st = g_cand_st_all + (size_t) row * NC;
    uint16_t * g_cand_p  = g_cand_p_all  + (size_t) row * NC;
    uint8_t  * g_cand_b  = g_cand_b_all  + (size_t) row * NC;
    uint32_t * st_row    = g_st_cur_all  + (size_t) row * M_BEAM;
    float    * co_row    = g_co_cur_all  + (size_t) row * M_BEAM;

    __shared__ float s_cand_c[NC];
    __shared__ float s_mn[8], s_mx[8];
    __shared__ int   s_wc2[2][8], s_wc[8];
    __shared__ uint32_t s_st_cur[M_BEAM];
    __shared__ float    s_co_cur[M_BEAM];

    uint32_t local_gen = 0u;
    if constexpr (G > 1) {
        if (grp == 0) {
            for (int i = tid; i < M_BEAM; i += BLOCK) {
                st_row[i] = (uint32_t) i * 0x01010101u;
                co_row[i] = (i == 0) ? 0.0f : 1e-4f * (float) i;
            }
        }
        ait2v_row_barrier(g_bar_cnt, g_bar_gen, row, G, local_gen);
    } else {
        for (int i = tid; i < M_BEAM; i += BLOCK) {
            s_st_cur[i] = (uint32_t) i * 0x01010101u;
            s_co_cur[i] = (i == 0) ? 0.0f : 1e-4f * (float) i;
        }
        __syncthreads();
    }

    const int lane_in_p = (G == 1) ? 0 : (tid & (G - 1));
    const int p_local   = (G == 1) ? tid : (tid / G);
    const int p         = grp * P_PER_CTA + p_local;

    for (int t = 0; t < n_steps; ++t) {
        const int s = n_steps - 1 - t;
        const float t0 = xr[s * 4 + 0] * inv_s, t1 = xr[s * 4 + 1] * inv_s;
        const float t2 = xr[s * 4 + 2] * inv_s, t3 = xr[s * 4 + 3] * inv_s;
        const float w0 = col_w ? col_w[s * 4 + 0] : 1.0f;
        const float w1 = col_w ? col_w[s * 4 + 1] : 1.0f;
        const float w2 = col_w ? col_w[s * 4 + 2] : 1.0f;
        const float w3 = col_w ? col_w[s * 4 + 3] : 1.0f;

        const uint32_t ps_sh = ((G > 1) ? st_row[p] : s_st_cur[p]) << 8;
        const float pc       = (G > 1) ? co_row[p] : s_co_cur[p];

        float bc0 = 1e30f, bc1 = 1e30f, bc2 = 1e30f, bc3 = 1e30f;
        uint32_t bs0 = 0u, bs1 = 0u, bs2 = 0u, bs3 = 0u;
        uint8_t  bb0 = 255u, bb1 = 255u, bb2 = 255u, bb3 = 255u;

        for (uint32_t b = (uint32_t) lane_in_p; b < 256u; b += (uint32_t) G) {
            const uint32_t nst = ps_sh | b;
            const uint32_t q   = dev_ait2v_q4(nst);
            const float d0 = t0 - ((float) ( q        & 0xFFu) - AIT2V_CENTRE);
            const float d1 = t1 - ((float) ((q >>  8) & 0xFFu) - AIT2V_CENTRE);
            const float d2 = t2 - ((float) ((q >> 16) & 0xFFu) - AIT2V_CENTRE);
            const float d3 = t3 - ((float) ((q >> 24) & 0xFFu) - AIT2V_CENTRE);
            const float c  = fmaf(w3 * d3, d3, fmaf(w2 * d2, d2, fmaf(w1 * d1, d1, fmaf(w0 * d0, d0, pc))));
            ait2v_ins4(c, nst, (uint8_t) b,
                       bc0, bc1, bc2, bc3, bs0, bs1, bs2, bs3, bb0, bb1, bb2, bb3);
        }

        if constexpr (G > 1) {
            #pragma unroll
            for (int off = G >> 1; off > 0; off >>= 1) {
                const float oc0 = __shfl_xor_sync(0xFFFFFFFFu, bc0, off);
                const float oc1 = __shfl_xor_sync(0xFFFFFFFFu, bc1, off);
                const float oc2 = __shfl_xor_sync(0xFFFFFFFFu, bc2, off);
                const float oc3 = __shfl_xor_sync(0xFFFFFFFFu, bc3, off);
                const uint32_t os0 = __shfl_xor_sync(0xFFFFFFFFu, bs0, off);
                const uint32_t os1 = __shfl_xor_sync(0xFFFFFFFFu, bs1, off);
                const uint32_t os2 = __shfl_xor_sync(0xFFFFFFFFu, bs2, off);
                const uint32_t os3 = __shfl_xor_sync(0xFFFFFFFFu, bs3, off);
                const uint32_t ob0 = __shfl_xor_sync(0xFFFFFFFFu, (uint32_t) bb0, off);
                const uint32_t ob1 = __shfl_xor_sync(0xFFFFFFFFu, (uint32_t) bb1, off);
                const uint32_t ob2 = __shfl_xor_sync(0xFFFFFFFFu, (uint32_t) bb2, off);
                const uint32_t ob3 = __shfl_xor_sync(0xFFFFFFFFu, (uint32_t) bb3, off);
                ait2v_ins4(oc0, os0, (uint8_t) ob0, bc0, bc1, bc2, bc3, bs0, bs1, bs2, bs3, bb0, bb1, bb2, bb3);
                ait2v_ins4(oc1, os1, (uint8_t) ob1, bc0, bc1, bc2, bc3, bs0, bs1, bs2, bs3, bb0, bb1, bb2, bb3);
                ait2v_ins4(oc2, os2, (uint8_t) ob2, bc0, bc1, bc2, bc3, bs0, bs1, bs2, bs3, bb0, bb1, bb2, bb3);
                ait2v_ins4(oc3, os3, (uint8_t) ob3, bc0, bc1, bc2, bc3, bs0, bs1, bs2, bs3, bb0, bb1, bb2, bb3);
            }
        }

        if (lane_in_p == 0) {
            const int idx0 = p * 4;
            g_cand_c[idx0 + 0]  = bc0; g_cand_c[idx0 + 1]  = bc1; g_cand_c[idx0 + 2]  = bc2; g_cand_c[idx0 + 3]  = bc3;
            g_cand_st[idx0 + 0] = bs0; g_cand_st[idx0 + 1] = bs1; g_cand_st[idx0 + 2] = bs2; g_cand_st[idx0 + 3] = bs3;
            g_cand_p[idx0 + 0]  = (uint16_t) p; g_cand_p[idx0 + 1] = (uint16_t) p;
            g_cand_p[idx0 + 2]  = (uint16_t) p; g_cand_p[idx0 + 3] = (uint16_t) p;
            g_cand_b[idx0 + 0]  = bb0; g_cand_b[idx0 + 1]  = bb1; g_cand_b[idx0 + 2]  = bb2; g_cand_b[idx0 + 3]  = bb3;
            if constexpr (G == 1) {
                s_cand_c[idx0 + 0] = bc0; s_cand_c[idx0 + 1] = bc1;
                s_cand_c[idx0 + 2] = bc2; s_cand_c[idx0 + 3] = bc3;
            }
        }

        if constexpr (G > 1) {
            ait2v_row_barrier(g_bar_cnt, g_bar_gen, row, G, local_gen);
        } else {
            __syncthreads();
        }

        if (grp == 0) {
            // Load NC=1024 candidate costs once into 4 registers per thread (zero SMEM loads during search!).
            const float v0 = (G > 1) ? g_cand_c[tid]       : s_cand_c[tid];
            const float v1 = (G > 1) ? g_cand_c[tid + 256] : s_cand_c[tid + 256];
            const float v2 = (G > 1) ? g_cand_c[tid + 512] : s_cand_c[tid + 512];
            const float v3 = (G > 1) ? g_cand_c[tid + 768] : s_cand_c[tid + 768];
            float lmn = fminf(fminf(v0, v1), fminf(v2, v3));
            float lmx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                lmn = fminf(lmn, __shfl_xor_sync(0xFFFFFFFFu, lmn, d));
                lmx = fmaxf(lmx, __shfl_xor_sync(0xFFFFFFFFu, lmx, d));
            }
            if (lane == 0) { s_mn[warp] = lmn; s_mx[warp] = lmx; }
            __syncthreads();
            float mn = s_mn[0], mx = s_mx[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) { mn = fminf(mn, s_mn[w]); mx = fmaxf(mx, s_mx[w]); }
            float lo = mn, hi = mx;
            const float mn_all = mn;

            // Double-buffered s_wc2[2][8] -> 1 __syncthreads() per binary-search iteration (12 total vs 36!).
            for (int it = 0; it < ITERS_THR; ++it) {
                const float mid = 0.5f * (lo + hi);
                int lc = (v0 <= mid) + (v1 <= mid) + (v2 <= mid) + (v3 <= mid);
                #pragma unroll
                for (int d = 16; d > 0; d >>= 1) lc += __shfl_xor_sync(0xFFFFFFFFu, lc, d);
                const int buf = it & 1;
                if (lane == 0) s_wc2[buf][warp] = lc;
                __syncthreads();
                const int tot = s_wc2[buf][0] + s_wc2[buf][1] + s_wc2[buf][2] + s_wc2[buf][3]
                              + s_wc2[buf][4] + s_wc2[buf][5] + s_wc2[buf][6] + s_wc2[buf][7];
                if (tot >= M_BEAM) hi = mid; else lo = mid;
            }

            const float cut = hi;
            int out_cnt = 0;
            for (int eq = 0; eq < 2 && out_cnt < M_BEAM; ++eq) {
                for (int pass = 0; pass < 4 && out_cnt < M_BEAM; ++pass) {
                    const int i = pass * BLOCK + tid;
                    const float cv = (pass == 0) ? v0 : (pass == 1) ? v1 : (pass == 2) ? v2 : v3;
                    const bool pred = eq ? (cv == cut) : (cv < cut);
                    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, pred);
                    if (lane == 0) s_wc[warp] = __popc(mask);
                    __syncthreads();
                    int my_off = out_cnt, off_w = out_cnt;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        if (w == warp) my_off = off_w;
                        off_w += s_wc[w];
                    }
                    if (pred) {
                        const int pos = my_off + __popc(mask & ((1u << lane) - 1u));
                        if (pos < M_BEAM) {
                            const uint32_t nst = g_cand_st[i];
                            const float nco = cv - mn_all;
                            if constexpr (G > 1) {
                                st_row[pos] = nst;
                                co_row[pos] = nco;
                            } else {
                                s_st_cur[pos] = nst;
                                s_co_cur[pos] = nco;
                            }
                            bp_p[t * M_BEAM + pos] = g_cand_p[i];
                            bp_by[t * M_BEAM + pos] = g_cand_b[i];
                        }
                    }
                    out_cnt = off_w;
                    __syncthreads();
                }
            }
        }

        if constexpr (G > 1) {
            ait2v_row_barrier(g_bar_cnt, g_bar_gen, row, G, local_gen);
        } else {
            __syncthreads();
        }
    }

    if (grp != 0) return;

    if (tid == 0) {
        int best = 0;
        float bc = (G > 1) ? co_row[0] : s_co_cur[0];
        for (int i = 1; i < M_BEAM; ++i) {
            const float v = (G > 1) ? co_row[i] : s_co_cur[i];
            if (v < bc) { bc = v; best = i; }
        }
        int cur = best;
        for (int t = n_steps - 1; t >= 0; --t) {
            wr[n_steps - 1 - t] = bp_by[t * M_BEAM + cur];
            cur = bp_p[t * M_BEAM + cur];
        }
        tails[r_loc] = ((uint32_t) cur * 0x01010101u) & 0x00FFFFFFu;
    }
    __syncthreads();

    // Parallel 256-thread double-precision weighted FP16 row-scale refit
    const uint32_t tl = tails[r_loc];
    double lnum = 0.0, lden = 0.0;
    for (int s = tid; s < n_steps; s += BLOCK) {
        const uint32_t b0 = wr[s];
        const uint32_t b1 = (s + 1 < n_steps) ? wr[s + 1] : ((tl >> ((s + 1 - n_steps) * 8)) & 0xFFu);
        const uint32_t b2 = (s + 2 < n_steps) ? wr[s + 2] : ((tl >> ((s + 2 - n_steps) * 8)) & 0xFFu);
        const uint32_t b3 = (s + 3 < n_steps) ? wr[s + 3] : ((tl >> ((s + 3 - n_steps) * 8)) & 0xFFu);
        const uint32_t q  = dev_ait2v_q4(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const double qf = (double) ((q >> (8 * j)) & 0xFFu) - (double) AIT2V_CENTRE;
            const double w  = col_w ? (double) col_w[4 * s + j] : 1.0;
            lnum += w * qf * (double) xr[4 * s + j];
            lden += w * qf * qf;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lnum += __shfl_xor_sync(0xFFFFFFFFu, lnum, off);
        lden += __shfl_xor_sync(0xFFFFFFFFu, lden, off);
    }
    __shared__ double s_dn[8], s_dd[8];
    if (lane == 0) { s_dn[warp] = lnum; s_dd[warp] = lden; }
    __syncthreads();
    if (tid == 0) {
        double num = 0.0, den = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { num += s_dn[w]; den += s_dd[w]; }
        const float df = (den > 1e-18 && num > 0.0) ? (float) (num / den) : d_cur;
        half dh = __float2half(df);
        const uint16_t bits = __half_as_ushort(dh);
        if ((bits & 0x7C00u) == 0x7C00u || __half2float(dh) <= 0.0f) dh = __float2half(d_cur);
        d_out[r_loc] = dh;
    }
}

// -------------------------------------------------------------------------------------------------
// 2. AIT25V GPU Exact 2-Pass Tail-Biting Viterbi (L=16, S=2048, FP16 SMEM cost, R=512 & R=256!)
// -------------------------------------------------------------------------------------------------
template <int RING_K>
__global__ void __launch_bounds__(256) k_ait25v_enc_tb(
        const float * __restrict__ x_rot,   // [M, K]
        const float * __restrict__ col_w,   // [K] (nullable)
        const float * __restrict__ d_seg,   // [M * n_seg]
        uint8_t     * __restrict__ w_out,   // packed GGUF slabs
        uint8_t     * __restrict__ g_bp,    // [M * n_blk, STEPS, S]
        int M, int K, int n_seg, int only_blk = -1,
        int row_base = 0, int exp_rows = 0, int cw_stride = 0) {
    constexpr int L      = AIT25V_L_BITS;       // 16
    constexpr int S      = 1 << (L - 5);        // 2048
    constexpr int STEPS  = RING_K / 2;          // 256 or 128
    constexpr int WORDS  = (RING_K == 512) ? 40 : 20;
    constexpr int MASK_L = AIT25V_MASK;
    constexpr int LOCK_N = (L + 4) / 5;         // 4

    const int n_blk = K / RING_K;
    const int active_blks = (only_blk >= 0) ? 1 : n_blk;
    const int ring  = blockIdx.x;
    if (ring >= M * active_blks) return;
    const int row = ring / active_blks;
    const int blk = (only_blk >= 0) ? only_blk : (ring % n_blk);
    const int seg = (blk * RING_K) / AIT25V_K_SEG;
    const float scale_d = d_seg[(size_t) row * n_seg + seg];
    const int slab = row >> 4, r_loc = row & 15;
    const size_t pay_b  = (size_t) n_blk * (size_t) (WORDS * 16) * 4u;
    const size_t slab_b = pay_b + (size_t) 16 * (size_t) n_seg * 2u;
    uint32_t * W_blk = reinterpret_cast<uint32_t *>(w_out + (size_t) slab * slab_b) + (size_t) blk * (size_t) (WORDS * 16);
    const int tid = threadIdx.x;

    if (scale_d <= 0.0f) {
        for (int w = tid; w < WORDS; w += 256) W_blk[w * 16 + r_loc] = 0u;
        return;
    }

    const float inv_d = 1.0f / scale_d;
    const float * xr  = x_rot + (size_t) row * (size_t) K + (size_t) blk * RING_K;
    const float * cw  = col_w ? (col_w + aitvl_exp_off(row_base + row, exp_rows, cw_stride) + (size_t) blk * RING_K) : nullptr;
    uint8_t * bp = g_bp + (size_t) ring * (size_t) STEPS * (size_t) S;

    __shared__ __align__(16) half s_h[2][S];
    __shared__ uint8_t s_sym[STEPS];
    __shared__ int     s_lock_st;
    __shared__ float   s_minv;

    int cur_b = 0;
    auto do_step = [&](int t, int rec, int forced_sym) {
        const float x0 = xr[2 * t] * inv_d, x1 = xr[2 * t + 1] * inv_d;
        const float w0 = cw ? cw[2 * t] : 1.0f, w1 = cw ? cw[2 * t + 1] : 1.0f;
        const int nxt_b = cur_b ^ 1;
        for (int ns = tid; ns < S; ns += 256) {
            if (forced_sym >= 0 && ((ns >> 6) & 31) != forced_sym) { s_h[nxt_b][ns] = __float2half(1e4f); continue; }
            const int base = (ns << 5) & (S - 1);
            const uint32_t edge_hi = (uint32_t) ns << 5;
            float best = 1e30f; int best_p = 0;
            #pragma unroll 4
            for (int p = 0; p < 32; ++p) {
                const int s_old = base | p;
                const uint32_t edge = (edge_hi | (uint32_t) p) & MASK_L;
                const uint32_t pr = edge * AIT25V_K_MULT;
                const uint32_t sr = pr - 15u * ((pr >> 4) & 0x0F0F0F0Fu);
                const float y0 = (float) ((int) (sr & 0xFFu) + (int) ((sr >> 8) & 0xFFu) - 30);
                const float y1 = (float) ((int) ((sr >> 16) & 0xFFu) + (int) (sr >> 24) - 30);
                const float d0 = y0 - x0, d1 = y1 - x1;
                const float c  = __half2float(s_h[cur_b][s_old]) + w0 * d0 * d0 + w1 * d1 * d1;
                if (c < best) { best = c; best_p = p; }
            }
            s_h[nxt_b][ns] = __float2half(fminf(best, 60000.0f));
            if (rec >= 0) bp[(size_t) rec * S + ns] = (uint8_t) best_p;
        }
        __syncthreads();
        cur_b = nxt_b;
    };
    auto renorm = [&]() {
        if (tid == 0) {
            float m = __half2float(s_h[cur_b][0]);
            for (int s = 1; s < S; ++s) { const float v = __half2float(s_h[cur_b][s]); if (v < m) m = v; }
            s_minv = m;
        }
        __syncthreads();
        for (int s = tid; s < S; s += 256) s_h[cur_b][s] = __float2half(__half2float(s_h[cur_b][s]) - s_minv);
        __syncthreads();
    };

    for (int s = tid; s < S; s += 256) s_h[cur_b][s] = __float2half(0.0f);
    __syncthreads();
    for (int t = STEPS - 16; t < STEPS; ++t) do_step(t, -1, -1);
    renorm();
    for (int t = 0; t < STEPS; ++t) {
        do_step(t, t, -1);
        if ((t & 63) == 63) renorm();
    }
    if (tid == 0) {
        const int MID = STEPS / 2;
        const int lock_t = (MID + LOCK_N - 1) % STEPS;
        int best = 0; float bc = __half2float(s_h[cur_b][0]);
        for (int s = 1; s < S; ++s) { const float v = __half2float(s_h[cur_b][s]); if (v < bc) { bc = v; best = s; } }
        int s = best;
        int anchor_s = 0;
        for (int t = STEPS - 1; t >= 0; --t) {
            if (t == lock_t) anchor_s = s;
            const int p = bp[(size_t) t * S + s];
            s_sym[t] = (uint8_t) ((s >> 6) & 31);
            s = ((s << 5) & (S - 1)) | p;
        }
        s_lock_st = anchor_s;
    }
    __syncthreads();

    // Pass 2: true zero-seam midpoint-locked closure
    const int MID = STEPS / 2;
    const int lock_st = s_lock_st;
    for (int s = tid; s < S; s += 256) s_h[cur_b][s] = __float2half((s == lock_st) ? 0.0f : 60000.0f);
    __syncthreads();
    for (int k = 0; k < STEPS; ++k) {
        const int t = (MID + LOCK_N + k) % STEPS;
        const int forced = (k >= STEPS - LOCK_N) ? (int) s_sym[t] : -1;
        do_step(t, k, forced);
        if ((k & 63) == 63) renorm();
    }
    if (tid == 0) {
        int s = lock_st;
        uint32_t w40[40];
        for (int i = 0; i < WORDS; ++i) w40[i] = 0u;
        for (int k = STEPS - 1; k >= 0; --k) {
            const int t = (MID + LOCK_N + k) % STEPS;
            const int p = bp[(size_t) k * S + s];
            s_sym[t] = (uint8_t) ((s >> 6) & 31);
            s = ((s << 5) & (S - 1)) | p;
        }
        for (int t = 0; t < STEPS; ++t) {
            const uint32_t sym = s_sym[t] & 31u;
            const int bit = t * 5, wi = bit >> 5, sh = bit & 31;
            w40[wi] |= sym << sh;
            if (sh > 27) w40[(wi + 1 == WORDS) ? 0 : (wi + 1)] |= sym >> (32 - sh);
        }
        for (int w = 0; w < WORDS; ++w) W_blk[w * 16 + r_loc] = w40[w];
    }
}

__global__ void k_ait25v_refit_scales(
        const float * __restrict__ x_rot,
        const float * __restrict__ col_w,
        const float * __restrict__ d_in,
        uint8_t * __restrict__ w_out,
        int M, int K, int n_seg,
        int exp_rows = 0, int cw_stride = 0) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * n_seg) return;
    const int row = idx / n_seg, seg = idx % n_seg;
    if (col_w) col_w += aitvl_exp_off(row, exp_rows, cw_stride);
    const int R = (K % 512 == 0) ? 512 : 256;
    const int n_blk = K / R, WORDS = (R == 512) ? 40 : 20, STEPS = R / 2, NBITS = R / 2 * 5;
    const int slab = row >> 4, r_loc = row & 15;
    const size_t pay_b  = (size_t) n_blk * (size_t) (WORDS * 16) * 4u;
    const size_t slab_b = pay_b + (size_t) 16 * (size_t) n_seg * 2u;
    const uint32_t * W_s = reinterpret_cast<const uint32_t *>(w_out + (size_t) slab * slab_b);
    half * scales = reinterpret_cast<half *>(w_out + (size_t) slab * slab_b + pay_b);

    const int k0 = seg * AIT25V_K_SEG, k1 = min(k0 + AIT25V_K_SEG, K);
    double num = 0.0, den = 0.0;
    for (int blk = k0 / R; blk * R < k1; ++blk) {
        const uint32_t * wb = W_s + (size_t) blk * (size_t) (WORDS * 16);
        for (int st = 0; st < STEPS; ++st) {
            const int start = (st * 5 - (AIT25V_L_BITS - 5) + NBITS) % NBITS;
            const int wi = start >> 5, sh = start & 31;
            const uint32_t lo = wb[wi * 16 + r_loc];
            const uint32_t hi = wb[((wi + 1 == WORDS) ? 0 : (wi + 1)) * 16 + r_loc];
            const uint32_t sL = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT25V_MASK;
            const uint32_t pr = sL * AIT25V_K_MULT;
            const uint32_t sr = pr - 15u * ((pr >> 4) & 0x0F0F0F0Fu);
            const double q0 = (double) ((int) (sr & 0xFFu) + (int) ((sr >> 8) & 0xFFu)) - (double) AIT25V_CENTRE;
            const double q1 = (double) ((int) ((sr >> 16) & 0xFFu) + (int) (sr >> 24)) - (double) AIT25V_CENTRE;
            const int i0 = blk * R + 2 * st, i1 = i0 + 1;
            const double w0 = col_w ? (double) col_w[i0] : 1.0;
            const double w1 = col_w ? (double) col_w[i1] : 1.0;
            num += w0 * q0 * (double) x_rot[(size_t) row * K + i0] + w1 * q1 * (double) x_rot[(size_t) row * K + i1];
            den += w0 * q0 * q0 + w1 * q1 * q1;
        }
    }
    const float fb = d_in[idx];
    const float df = (den > 1e-18 && num > 0.0) ? (float) (num / den) : fb;
    half dh = __float2half(df);
    if ((__half_as_ushort(dh) & 0x7C00u) == 0x7C00u || __half2float(dh) <= 0.0f) dh = __float2half(fb);
    scales[(size_t) r_loc * n_seg + seg] = dh;
}

// -------------------------------------------------------------------------------------------------
// 3. AIT3V GPU 2-Pass Midpoint-Rolled Beam Viterbi Encoder (R=512 & R=256, fast threshold beam!)
// -------------------------------------------------------------------------------------------------
template <int RING_K, int M_BEAM, int T_PER_P>
__global__ void k_ait3v_enc_tb(
        const float * __restrict__ x_rot,
        const float * __restrict__ col_w,
        const float * __restrict__ d_row,
        uint8_t     * __restrict__ w_out,
        uint16_t    * __restrict__ g_bp_p,  // [M * n_blk, n_steps, M_BEAM]
        uint8_t     * __restrict__ g_bp_b,  // [M * n_blk, n_steps, M_BEAM]
        int M, int K, int only_blk = -1,
        int row_base = 0, int exp_rows = 0, int cw_stride = 0) {
    constexpr int N_STEPS  = RING_K / 4; // 128 or 64
    constexpr int MASK_S   = N_STEPS - 1;
    constexpr int CW_WORDS = RING_K / 16;
    constexpr int FW_WORDS = RING_K / 32;
    constexpr int BLK_B    = (RING_K / 256) * 1536;
    constexpr int CW_BYTES = 16 * CW_WORDS * 4;
    constexpr int NC       = M_BEAM * T_PER_P;
    constexpr int BLOCK    = 256;

    extern __shared__ uint8_t dyn_smem[];
    uint32_t * st_cur  = reinterpret_cast<uint32_t *>(dyn_smem);
    uint32_t * st_nxt  = st_cur + M_BEAM;
    float    * co_cur  = reinterpret_cast<float *>(st_nxt + M_BEAM);
    float    * co_nxt  = co_cur + M_BEAM;
    float    * cand_c  = co_nxt + M_BEAM;
    uint32_t * cand_st = reinterpret_cast<uint32_t *>(cand_c + NC);
    uint16_t * cand_p  = reinterpret_cast<uint16_t *>(cand_st + NC);
    uint8_t  * cand_b  = reinterpret_cast<uint8_t *>(cand_p + NC);
    __shared__ float s_tab[4][61];
    __shared__ float s_mn[8], s_mx[8], thr_lo, thr_hi;
    __shared__ int   s_cnt, s_out;
    __shared__ uint8_t s_syms[N_STEPS];
    __shared__ uint32_t s_mid_g;

    const int n_blk = K / RING_K;
    const int active_blks = (only_blk >= 0) ? 1 : n_blk;
    const int ring  = blockIdx.x;
    if (ring >= M * active_blks) return;
    const int row = ring / active_blks;
    const int blk = (only_blk >= 0) ? only_blk : (ring % n_blk);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float d_sc = d_row[row];
    const int slab = row >> 4, r_loc = row & 15;
    const size_t pay_b  = (size_t) n_blk * (size_t) BLK_B;
    const size_t slab_b = pay_b + 32u;
    uint8_t  * bp_blk = w_out + (size_t) slab * slab_b + (size_t) blk * (size_t) BLK_B;
    uint32_t * cw_dst = reinterpret_cast<uint32_t *>(bp_blk) + (size_t) r_loc * CW_WORDS;
    uint32_t * fw_dst = reinterpret_cast<uint32_t *>(bp_blk + CW_BYTES) + (size_t) r_loc * FW_WORDS;

    if (d_sc <= 0.0f) {
        for (int i = tid; i < CW_WORDS; i += BLOCK) cw_dst[i] = 0u;
        for (int i = tid; i < FW_WORDS; i += BLOCK) fw_dst[i] = 0u;
        return;
    }

    const float * xr = x_rot + (size_t) row * (size_t) K + (size_t) blk * RING_K;
    const float * cw = col_w ? (col_w + aitvl_exp_off(row_base + row, exp_rows, cw_stride) + (size_t) blk * RING_K) : nullptr;
    uint16_t * bp_p  = g_bp_p + (size_t) ring * (size_t) N_STEPS * M_BEAM;
    uint8_t  * bp_by = g_bp_b + (size_t) ring * (size_t) N_STEPS * M_BEAM;

    auto run_pass = [&](int roll, uint32_t init_g, bool lock_end, uint32_t end_g) {
        for (int i = tid; i < M_BEAM; i += BLOCK) {
            st_cur[i] = lock_end ? init_g : ((uint32_t) i * 0x01010101u);
            co_cur[i] = (i == 0) ? 0.0f : (lock_end ? 1e20f : 1e-4f * i);
        }
        __syncthreads();
        for (int t = 0; t < N_STEPS; ++t) {
            const int tx = (t + roll) & MASK_S;
            const int ph = tx & 3;
            if (tid < 244) {
                const int v = tid / 61, c = tid - v * 61;
                const float xv = xr[4 * tx + v];
                const float wv = cw ? cw[4 * tx + v] : 1.0f;
                const float q0 = ((float) c - AIT3V_CENTRE) * d_sc;
                const float q1 = ((float) (c + AIT3V_DELTA) - AIT3V_CENTRE) * d_sc;
                const float e0 = (xv - q0) * (xv - q0), e1 = (xv - q1) * (xv - q1);
                s_tab[v][c] = wv * (e0 < e1 ? e0 : e1);
            }
            __syncthreads();

            int c_bits = 0; uint32_t forced_low = 0u;
            if (lock_end) {
                const int rem = ((N_STEPS - 1) - t) * 8;
                if (rem < 24) { c_bits = 8; forced_low = (end_g >> rem) & 0xFFu; }
            }
            const int ns = 1 << (8 - c_bits);
            const float base_c = co_cur[0];
            for (int p = tid; p < M_BEAM; p += BLOCK) {
                const uint32_t ps_sh = st_cur[p] << 8;
                const float pc = co_cur[p] - base_c;
                float best_c[T_PER_P]; uint32_t best_st[T_PER_P]; uint8_t best_by[T_PER_P];
                #pragma unroll
                for (int k = 0; k < T_PER_P; ++k) { best_c[k] = 1e30f; best_st[k] = 0u; best_by[k] = 0u; }
                for (int si = 0; si < ns; ++si) {
                    const uint32_t sym = (c_bits == 8) ? forced_low : (uint32_t) si;
                    const uint32_t nst = ps_sh | sym;
                    const uint32_t c4  = dev_ait3v_coarse(nst, ph);
                    const float c = pc + s_tab[0][c4 & 0xFFu] + s_tab[1][(c4 >> 8) & 0xFFu]
                                       + s_tab[2][(c4 >> 16) & 0xFFu] + s_tab[3][(c4 >> 24) & 0xFFu];
                    if (c < best_c[T_PER_P - 1]) {
                        int pos = T_PER_P - 1;
                        while (pos > 0 && c < best_c[pos - 1]) {
                            best_c[pos] = best_c[pos - 1]; best_st[pos] = best_st[pos - 1]; best_by[pos] = best_by[pos - 1]; --pos;
                        }
                        best_c[pos] = c; best_st[pos] = nst; best_by[pos] = (uint8_t) sym;
                    }
                }
                #pragma unroll
                for (int k = 0; k < T_PER_P; ++k) {
                    const int idx = p * T_PER_P + k;
                    cand_c[idx] = best_c[k]; cand_st[idx] = best_st[k]; cand_p[idx] = (uint16_t) p; cand_b[idx] = best_by[k];
                }
            }
            __syncthreads();

            float lmn = 1e30f, lmx = -1e30f;
            for (int i = tid; i < NC; i += BLOCK) { const float v = cand_c[i]; lmn = fminf(lmn, v); lmx = fmaxf(lmx, v); }
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                lmn = fminf(lmn, __shfl_xor_sync(0xFFFFFFFFu, lmn, d));
                lmx = fmaxf(lmx, __shfl_xor_sync(0xFFFFFFFFu, lmx, d));
            }
            if (lane == 0) { s_mn[warp] = lmn; s_mx[warp] = lmx; }
            __syncthreads();
            if (tid == 0) {
                float mn = s_mn[0], mx = s_mx[0];
                #pragma unroll
                for (int w = 1; w < 8; ++w) { mn = fminf(mn, s_mn[w]); mx = fmaxf(mx, s_mx[w]); }
                thr_lo = mn; thr_hi = mx;
            }
            __syncthreads();
            for (int it = 0; it < 12; ++it) {
                if (tid == 0) s_cnt = 0;
                __syncthreads();
                const float mid = 0.5f * (thr_lo + thr_hi);
                int lc = 0;
                for (int i = tid; i < NC; i += BLOCK) lc += (cand_c[i] <= mid);
                #pragma unroll
                for (int d = 16; d > 0; d >>= 1) lc += __shfl_xor_sync(0xFFFFFFFFu, lc, d);
                if (lane == 0 && lc) atomicAdd(&s_cnt, lc);
                __syncthreads();
                if (tid == 0) { if (s_cnt >= M_BEAM) thr_hi = mid; else thr_lo = mid; }
                __syncthreads();
            }
            if (tid == 0) s_out = 0;
            __syncthreads();
            const float cut = thr_hi;
            for (int i = tid; i < NC; i += BLOCK) {
                if (cand_c[i] < cut) {
                    const int pos = atomicAdd(&s_out, 1);
                    if (pos < M_BEAM) {
                        st_nxt[pos] = cand_st[i]; co_nxt[pos] = cand_c[i];
                        bp_p[t * M_BEAM + pos] = cand_p[i]; bp_by[t * M_BEAM + pos] = cand_b[i];
                    }
                }
            }
            __syncthreads();
            if (s_out < M_BEAM) {
                for (int i = tid; i < NC; i += BLOCK) {
                    if (cand_c[i] == cut) {
                        const int pos = atomicAdd(&s_out, 1);
                        if (pos < M_BEAM) {
                            st_nxt[pos] = cand_st[i]; co_nxt[pos] = cand_c[i];
                            bp_p[t * M_BEAM + pos] = cand_p[i]; bp_by[t * M_BEAM + pos] = cand_b[i];
                        }
                    }
                }
                __syncthreads();
            }
            for (int i = tid; i < M_BEAM; i += BLOCK) { st_cur[i] = st_nxt[i]; co_cur[i] = co_nxt[i]; }
            __syncthreads();
        }
        if (tid == 0) {
            int best = 0; float bc = co_cur[0];
            for (int i = 1; i < M_BEAM; ++i) if (co_cur[i] < bc) { bc = co_cur[i]; best = i; }
            int cur = best;
            const int mid_t = (N_STEPS / 2) - 1;
            for (int t = N_STEPS - 1; t >= 0; --t) {
                s_syms[(t + roll) & MASK_S] = bp_by[t * M_BEAM + cur];
                cur = bp_p[t * M_BEAM + cur];
                if (!lock_end && t == mid_t + 1) {
                    // Wait: extract 24-bit state after step mid_t once s_syms is filled below.
                }
            }
            if (!lock_end) {
                s_mid_g = ((uint32_t) s_syms[N_STEPS - 3] << 16)
                        | ((uint32_t) s_syms[N_STEPS - 2] << 8)
                        |  (uint32_t) s_syms[N_STEPS - 1];
            }
        }
        __syncthreads();
    };

    run_pass(N_STEPS / 2, 0u, false, 0u);
    const uint32_t mid_g = s_mid_g;
    run_pass(0, mid_g, true, mid_g);

    if (tid == 0) {
        uint8_t * sb = reinterpret_cast<uint8_t *>(cw_dst);
        for (int s = 0; s < N_STEPS; ++s) sb[s] = s_syms[s];
        for (int grp = 0; grp < N_STEPS / 8; ++grp) {
            uint32_t fw = 0u;
            for (int m = 0; m < 8; ++m) {
                const int s = grp * 8 + m;
                const uint32_t st = ((uint32_t) sb[(s - 3) & MASK_S] << 24)
                                  | ((uint32_t) sb[(s - 2) & MASK_S] << 16)
                                  | ((uint32_t) sb[(s - 1) & MASK_S] << 8)
                                  |  (uint32_t) sb[s];
                const uint32_t c4 = dev_ait3v_coarse(st, s & 3);
                for (int l = 0; l < 4; ++l) {
                    const float c = (float) ((c4 >> (8 * l)) & 0xFFu);
                    const float xv = xr[4 * s + l];
                    const float q0 = (c - AIT3V_CENTRE) * d_sc;
                    const float q1 = (c + (float) AIT3V_DELTA - AIT3V_CENTRE) * d_sc;
                    const uint32_t f = ((xv - q1) * (xv - q1) < (xv - q0) * (xv - q0)) ? 1u : 0u;
                    fw |= (f << (8 * l + m));
                }
            }
            fw_dst[grp] = fw;
        }
    }
}

__global__ void k_ait3v_refit_scales(
        const float * __restrict__ x_rot,
        const float * __restrict__ col_w,
        const float * __restrict__ d_in,
        uint8_t * __restrict__ w_out,
        int M, int K,
        int exp_rows = 0, int cw_stride = 0) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    if (col_w) col_w += aitvl_exp_off(row, exp_rows, cw_stride);
    const int R = (K % 512 == 0) ? 512 : 256;
    const int n_blk = K / R, n_steps = R / 4, mask_s = n_steps - 1;
    const int cw_words = R / 16, fw_words = R / 32, cw_bytes = 16 * cw_words * 4, blk_b = (R / 256) * 1536;
    const int slab = row >> 4, r_loc = row & 15;
    const size_t pay_b = (size_t) n_blk * (size_t) blk_b;
    uint8_t * slab_ptr = w_out + (size_t) slab * (pay_b + 32u);
    half * d_row = reinterpret_cast<half *>(slab_ptr + pay_b);

    double num = 0.0, den = 0.0;
    for (int blk = 0; blk < n_blk; ++blk) {
        const uint8_t * bp = slab_ptr + (size_t) blk * (size_t) blk_b;
        const uint8_t * sb = bp + (size_t) r_loc * (size_t) cw_words * 4u;
        const uint32_t * fw = reinterpret_cast<const uint32_t *>(bp + cw_bytes) + (size_t) r_loc * fw_words;
        for (int s = 0; s < n_steps; ++s) {
            const uint32_t st = ((uint32_t) sb[(s - 3) & mask_s] << 24)
                              | ((uint32_t) sb[(s - 2) & mask_s] << 16)
                              | ((uint32_t) sb[(s - 1) & mask_s] << 8)
                              |  (uint32_t) sb[s];
            const uint32_t c4 = dev_ait3v_coarse(st, s & 3);
            const uint32_t f4 = (fw[s >> 3] >> (s & 7)) & 0x01010101u;
            for (int l = 0; l < 4; ++l) {
                const int c = (int) ((c4 >> (8 * l)) & 0xFFu);
                const int f = (int) ((f4 >> (8 * l)) & 0x01u);
                const double qf = (double) (AIT3V_SC * c + AIT3V_DELTA * f) - (double) AIT3V_CENTRE;
                const int col = blk * R + 4 * s + l;
                const double w = col_w ? (double) col_w[col] : 1.0;
                num += w * qf * (double) x_rot[(size_t) row * K + col];
                den += w * qf * qf;
            }
        }
    }
    const float fb = d_in[row];
    const float df = (den > 1e-18 && num > 0.0) ? (float) (num / den) : fb;
    half dh = __float2half(df);
    if ((__half_as_ushort(dh) & 0x7C00u) == 0x7C00u || __half2float(dh) <= 0.0f) dh = __float2half(fb);
    d_row[r_loc] = dh;
}

// -------------------------------------------------------------------------------------------------
// 4. AIT35V GPU Exact 2-Pass Tail-Biting Viterbi (IH4_4b, L=18, S=2048, FP16 SMEM cost, R=512/256!)
// -------------------------------------------------------------------------------------------------
template <int RING_K>
__global__ void __launch_bounds__(256) k_ait35v_enc_tb(
        const float * __restrict__ x_rot,
        const float * __restrict__ col_w,
        const float * __restrict__ d_row,
        uint8_t     * __restrict__ w_out,
        uint8_t     * __restrict__ bt_buf,
        int M, int K, int only_blk = -1, int legacy_u2 = 0,
        int row_base = 0, int exp_rows = 0, int cw_stride = 0) {
    constexpr int L = AIT35V_L_BITS, O = L - 7, S = 1 << O; // L=18, O=11, S=2048
    constexpr int STEPS = RING_K / 2, MID = STEPS / 2;
    constexpr int ROW_WORDS = (RING_K == 512) ? 56 : 28;
    constexpr int ROW_BYTES = ROW_WORDS * 4;
    constexpr int BLK_B     = 16 * ROW_BYTES;
    const int n_blk = K / RING_K;
    const int active_blks = (only_blk >= 0) ? 1 : n_blk;
    const int b = blockIdx.x;
    if (b >= M * active_blks) return;
    const int row = b / active_blks;
    const int blk = (only_blk >= 0) ? only_blk : (b % n_blk);
    const int tid = threadIdx.x;

    const float unit = d_row[row];
    const int slab = row >> 4, r_loc = row & 15;
    const size_t pay_b = (size_t) n_blk * (size_t) BLK_B;
    uint32_t * dst = reinterpret_cast<uint32_t *>(w_out + (size_t) slab * (pay_b + 64u) + (size_t) blk * BLK_B + (size_t) r_loc * ROW_BYTES);
    if (unit <= 0.0f) {
        for (int i = tid; i < ROW_WORDS; i += 256) dst[i] = 0u;
        return;
    }

    __shared__ __align__(16) half s_h[2][S];
    __shared__ uint8_t s_syms[STEPS];
    __shared__ int     s_mid_st;
    __shared__ float   s_minv;

    const float * xb = x_rot + (size_t) row * (size_t) K + (size_t) blk * RING_K;
    const float * cw = col_w ? (col_w + aitvl_exp_off(row_base + row, exp_rows, cw_stride) + (size_t) blk * RING_K) : nullptr;
    const float inv_u = 1.0f / unit;
    const float ec_scale = legacy_u2 ? (unit * unit) : (col_w ? 0.0625f : 0.25f);
    uint8_t * bt = bt_buf + (size_t) b * (size_t) STEPS * (size_t) S;

    auto dec_pair = [](uint32_t st, int ph, int & q0, int & q1) {
        const uint32_t ka = (ph==0)?AIT35V_KA_0:(ph==1)?AIT35V_KA_1:(ph==2)?AIT35V_KA_2:AIT35V_KA_3;
        const uint32_t kb = (ph==0)?AIT35V_KB_0:(ph==1)?AIT35V_KB_1:(ph==2)?AIT35V_KB_2:AIT35V_KB_3;
        const uint32_t a = st * ka, b2 = st * kb;
        const uint32_t q = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b2 - 15u * ((b2 >> 4) & 0x0F0F0F0Fu));
        q0 = (int) ((q >> 16) & 0xFFu);
        q1 = (int) ((q >> 24) & 0xFFu);
    };
    auto renorm = [&](int buf) {
        uint32_t best = 0x7C00u;
        for (int s = tid; s < S; s += 256) {
            const uint32_t v = (uint32_t) __half_as_ushort(s_h[buf][s]);
            if (v < best) best = v;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        best = __reduce_min_sync(0xFFFFFFFFu, best);
#else
        for (int off = 16; off > 0; off >>= 1) best = min(best, __shfl_xor_sync(0xFFFFFFFFu, best, off));
#endif
        __shared__ uint32_t s_wm[8];
        if ((tid & 31) == 0) s_wm[tid >> 5] = best;
        __syncthreads();
        if (tid == 0) {
            uint32_t m = s_wm[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) m = min(m, s_wm[w]);
            s_minv = __half2float(__ushort_as_half((uint16_t) m));
        }
        __syncthreads();
        const float mv = s_minv;
        for (int s = tid; s < S; s += 256) s_h[buf][s] = __float2half(__half2float(s_h[buf][s]) - mv);
        __syncthreads();
    };

    // Pass 1: warm start MID steps -> find anchor state at p = 0
    for (int i = tid; i < S; i += 256) s_h[0][i] = __float2half((i == 0) ? 0.0f : 60000.0f);
    __syncthreads();
    int cur = 0;
    for (int t = 0; t < MID; ++t) {
        const int p = (STEPS - 1) - t;
        const int ph = t & 3;
        const float tx0 = xb[2 * p] * inv_u + AIT35V_CENTRE, tx1 = xb[2 * p + 1] * inv_u + AIT35V_CENTRE;
        const float w0 = cw ? cw[2 * p] : 1.0f, w1 = cw ? cw[2 * p + 1] : 1.0f;
        const int nxt_b = cur ^ 1;
        for (int nxt = tid; nxt < S; nxt += 256) {
            const int base = nxt >> 7;
            float best = 1e30f;
            #pragma unroll 4
            for (int hi = 0; hi < 128; ++hi) {
                const float pm = __half2float(s_h[cur][(hi << (O - 7)) | base]);
                int q0, q1; dec_pair(((uint32_t) hi << O) | (uint32_t) nxt, ph, q0, q1);
                const float d0 = tx0 - q0, d1 = tx1 - q1;
                best = fminf(best, fmaf((w0 * d0 * d0 + w1 * d1 * d1), ec_scale, pm));
            }
            s_h[nxt_b][nxt] = __float2half(fminf(best, 60000.0f));
        }
        cur = nxt_b;
        __syncthreads();
        if ((t & 63) == 63) renorm(cur);
    }
    if (tid == 0) {
        int bi = 0; float bv = __half2float(s_h[cur][0]);
        for (int i = 1; i < S; ++i) { const float v = __half2float(s_h[cur][i]); if (v < bv) { bv = v; bi = i; } }
        s_mid_st = bi;
    }
    __syncthreads();

    // Pass 2: exact closed ring starting and ending at mid
    const int mid = s_mid_st;
    for (int i = tid; i < S; i += 256) s_h[0][i] = __float2half((i == mid) ? 0.0f : 60000.0f);
    __syncthreads();
    cur = 0;
    for (int step = 0; step < STEPS; ++step) {
        const int t = (step + MID) & (STEPS - 1);
        const int p = (STEPS - 1) - t;
        const int ph = t & 3;
        const float tx0 = xb[2 * p] * inv_u + AIT35V_CENTRE, tx1 = xb[2 * p + 1] * inv_u + AIT35V_CENTRE;
        const float w0 = cw ? cw[2 * p] : 1.0f, w1 = cw ? cw[2 * p + 1] : 1.0f;
        const int nxt_b = cur ^ 1;
        uint8_t * btr = bt + (size_t) step * S;
        for (int nxt = tid; nxt < S; nxt += 256) {
            const int base = nxt >> 7;
            float best = 1e30f; int bhi = 0;
            #pragma unroll 4
            for (int hi = 0; hi < 128; ++hi) {
                const float pm = __half2float(s_h[cur][(hi << (O - 7)) | base]);
                int q0, q1; dec_pair(((uint32_t) hi << O) | (uint32_t) nxt, ph, q0, q1);
                const float d0 = tx0 - q0, d1 = tx1 - q1;
                const float m  = fmaf((w0 * d0 * d0 + w1 * d1 * d1), ec_scale, pm);
                if (m < best) { best = m; bhi = hi; }
            }
            s_h[nxt_b][nxt] = __float2half(fminf(best, 60000.0f));
            btr[nxt] = (uint8_t) bhi;
        }
        cur = nxt_b;
        __syncthreads();
        if ((step & 63) == 63) renorm(cur);
    }
    if (tid == 0) {
        int st = mid;
        for (int step = STEPS - 1; step >= 0; --step) {
            const int t = (step + MID) & (STEPS - 1);
            const int p = (STEPS - 1) - t;
            s_syms[p] = (uint8_t) (st & 127);
            const int hi = bt[(size_t) step * S + st];
            st = (hi << (O - 7)) | (st >> 7);
        }
        for (int i = 0; i < ROW_WORDS; ++i) dst[i] = 0u;
        for (int p = 0; p < STEPS; ++p) {
            const uint32_t sym = s_syms[p];
            const int bit = p * 7, wi = bit >> 5, sh = bit & 31;
            dst[wi] |= sym << sh;
            if (sh > 25) dst[(wi + 1 == ROW_WORDS) ? 0 : (wi + 1)] |= sym >> (32 - sh);
        }
    }
}

__global__ void k_ait35v_refit_scales(
        const float * __restrict__ x_rot,
        const float * __restrict__ col_w,
        const float * __restrict__ d_in,
        uint8_t * __restrict__ w_out,
        int M, int K,
        int exp_rows = 0, int cw_stride = 0) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    if (col_w) col_w += aitvl_exp_off(row, exp_rows, cw_stride);
    const int R = (K % 512 == 0) ? 512 : 256;
    const int n_blk = K / R, n_pairs = R / 2;
    const int row_words = (R == 512) ? 56 : 28, row_bytes = row_words * 4, blk_b = 16 * row_bytes;
    const int slab = row >> 4, r_loc = row & 15;
    const size_t pay_b = (size_t) n_blk * (size_t) blk_b;
    uint8_t * slab_ptr = w_out + (size_t) slab * (pay_b + 64u);
    float * d_row = reinterpret_cast<float *>(slab_ptr + pay_b);

    double num = 0.0, den = 0.0;
    for (int blk = 0; blk < n_blk; ++blk) {
        const uint32_t * rw = reinterpret_cast<const uint32_t *>(slab_ptr + (size_t) blk * blk_b + (size_t) r_loc * row_bytes);
        for (int p = 0; p < n_pairs; ++p) {
            const int bit = p * 7, wi = bit >> 5, sh = bit & 31;
            const uint32_t lo = rw[wi], hi = rw[(wi + 1 == row_words) ? 0 : (wi + 1)];
            const uint32_t s = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT35V_MASK;
            const int ph = ((n_pairs - 1) - p) & 3;
            const uint32_t ka = (ph==0)?AIT35V_KA_0:(ph==1)?AIT35V_KA_1:(ph==2)?AIT35V_KA_2:AIT35V_KA_3;
            const uint32_t kb = (ph==0)?AIT35V_KB_0:(ph==1)?AIT35V_KB_1:(ph==2)?AIT35V_KB_2:AIT35V_KB_3;
            const uint32_t a = s * ka, b = s * kb;
            const uint32_t q = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4) & 0x0F0F0F0Fu));
            const double q0 = (double) ((q >> 16) & 0xFFu) - (double) AIT35V_CENTRE;
            const double q1 = (double) ((q >> 24) & 0xFFu) - (double) AIT35V_CENTRE;
            const int i0 = blk * R + 2 * p, i1 = i0 + 1;
            const double w0 = col_w ? (double) col_w[i0] : 1.0;
            const double w1 = col_w ? (double) col_w[i1] : 1.0;
            num += w0 * q0 * (double) x_rot[(size_t) row * K + i0] + w1 * q1 * (double) x_rot[(size_t) row * K + i1];
            den += w0 * q0 * q0 + w1 * q1 * q1;
        }
    }
    const float fb = d_in[row];
    d_row[r_loc] = (den > 1e-18 && num > 0.0) ? (float) (num / den) : fb;
}


// -------------------------------------------------------------------------------------------------
// 5. AIT3V2 GPU Seam-Free 2-Pass Tail-Biting Viterbi (V=2, k=6, L=21, S=32768, IH4_ALT, SOA-16)
// -------------------------------------------------------------------------------------------------
static __device__ __forceinline__ void dev_ih4_alt_q01(uint32_t prod, float & q0, float & q1) {
    const uint32_t d = prod - 15u * ((prod >> 4) & 0x0F0F0F0Fu);
    q0 = (float) ((d & 0xFFu) + ((d >> 16) & 0xFFu));
    q1 = (float) (((d >> 8) & 0xFFu) + (d >> 24));
}

template <int RING_K>
__global__ void __launch_bounds__(256) k_ait3v2_enc_tb(
        const float * __restrict__ x_rot,
        const float * __restrict__ col_w,
        const float * __restrict__ d_row,
        uint8_t     * __restrict__ w_out,
        uint8_t     * __restrict__ bt_buf,
        half        * __restrict__ g_cost,
        int M, int K, int row_off, int blk_start, int blk_count, int legacy_u2 = 0,
        int exp_rows = 0, int cw_stride = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int L = AIT3V2_L_BITS, k = 6, O = L - k, S = 1 << O; // L=21, O=15, S=32768
    constexpr int STEPS = RING_K / 2, MID = STEPS / 2;
    constexpr int ROW_WORDS = (RING_K == 512) ? 48 : 24;
    constexpr int BLK_B     = 16 * ROW_WORDS * 4;
    constexpr uint32_t P_STEP = AIT3V2_K_MULT << O;
    const int n_blk = K / RING_K;
    const int job = blockIdx.x;
    const int row_loc = job / blk_count;
    const int blk = blk_start + (job - row_loc * blk_count);
    const int row = row_off + row_loc;
    if (row >= M || blk >= n_blk) return;
    const int tid = threadIdx.x;

    const float unit = d_row[row];
    const int slab = row >> 4, r_loc = row & 15;
    const size_t pay_b = (size_t) n_blk * (size_t) BLK_B;
    uint32_t * bw_soa = reinterpret_cast<uint32_t *>(w_out + (size_t) slab * (pay_b + 32u) + (size_t) blk * BLK_B);
    if (unit <= 1e-12f) {
        if (tid < ROW_WORDS) bw_soa[tid * 16 + r_loc] = 0u;
        return;
    }

    half * s_h0 = g_cost + (size_t) job * (size_t) 2 * S;
    half * s_h1 = s_h0 + S;
    __shared__ uint8_t s_syms[STEPS];
    __shared__ int s_anchor;
    __shared__ uint32_t s_min_key;
    __shared__ half s_min_val;
    __shared__ half s_wmin[8];
    __shared__ uint32_t s_wk[8];

    const float * xb = x_rot + (size_t) row * (size_t) K + (size_t) blk * RING_K;
    const float * cw = col_w ? (col_w + aitvl_exp_off(row, exp_rows, cw_stride) + (size_t) blk * RING_K) : nullptr;
    const float inv_u = 1.0f / unit;
    const float ec_scale = legacy_u2 ? (unit * unit) : (col_w ? 0.0625f : 0.25f);
    uint8_t * bt = bt_buf + (size_t) job * (size_t) STEPS * (size_t) S;

    auto argmin_all = [&](const half * cur) -> int {
        uint32_t best = 0x7C00FFFFu;
        for (int s = tid; s < S; s += 256) {
            const uint32_t key = ((uint32_t) __half_as_ushort(cur[s]) << 16) | (uint32_t) s;
            if (key < best) best = key;
        }
        best = __reduce_min_sync(0xFFFFFFFFu, best);
        if ((tid & 31) == 0) s_wk[tid >> 5] = best;
        __syncthreads();
        if (tid < 32) {
            uint32_t v = (tid < 8) ? s_wk[tid] : 0x7C00FFFFu;
            v = __reduce_min_sync(0xFFFFFFFFu, v);
            if (tid == 0) s_min_key = v;
        }
        __syncthreads();
        return (int) (s_min_key & 0xFFFFu);
    };
    auto renorm = [&](half * cur) {
        uint32_t best = 0x7C00u;
        for (int s = tid; s < S; s += 256) {
            const uint32_t v = (uint32_t) __half_as_ushort(cur[s]);
            if (v < best) best = v;
        }
        best = __reduce_min_sync(0xFFFFFFFFu, best);
        if ((tid & 31) == 0) s_wmin[tid >> 5] = __ushort_as_half((uint16_t) best);
        __syncthreads();
        if (tid < 32) {
            uint32_t v = (tid < 8) ? (uint32_t) __half_as_ushort(s_wmin[tid]) : 0x7C00u;
            v = __reduce_min_sync(0xFFFFFFFFu, v);
            if (tid == 0) s_min_val = __ushort_as_half((uint16_t) v);
        }
        __syncthreads();
        const float mv = __half2float(s_min_val);
        for (int s = tid; s < S; s += 256) cur[s] = __float2half(__half2float(cur[s]) - mv);
        __syncthreads();
    };
    auto run_fwd = [&](int roll, int pre_state) {
        half * cur = s_h0, * nxt_buf = s_h1;
        for (int step = 0; step < STEPS; ++step) {
            const int ri = (step + roll) & (STEPS - 1);
            const int p  = (STEPS - 1) - ri;
            const float tx0 = xb[2 * p + 0] * inv_u + AIT3V2_CENTRE;
            const float tx1 = xb[2 * p + 1] * inv_u + AIT3V2_CENTRE;
            const float w0  = cw ? cw[2 * p + 0] : 1.0f;
            const float w1  = cw ? cw[2 * p + 1] : 1.0f;
            uint8_t * btr = bt + (size_t) ri * S;
            for (int nxt = tid; nxt < S; nxt += 256) {
                const int base = nxt >> k;
                uint32_t prod = (uint32_t) nxt * AIT3V2_K_MULT;
                float best = 1e30f; int bhi = 0;
                #pragma unroll 4
                for (int hi = 0; hi < 64; ++hi) {
                    const int prev = (hi << (O - k)) | base;
                    float q0, q1;
                    dev_ih4_alt_q01(prod, q0, q1);
                    prod += P_STEP;
                    const float d0 = tx0 - q0, d1 = tx1 - q1;
                    const float ec = (w0 * d0 * d0 + w1 * d1 * d1) * ec_scale;
                    const float m = (step == 0)
                        ? ((pre_state < 0 || prev == pre_state) ? ec : 60000.0f)
                        : (__half2float(cur[prev]) + ec);
                    if (m < best) { best = m; bhi = hi; }
                }
                nxt_buf[nxt] = __float2half(fminf(best, 60000.0f));
                if (pre_state >= 0 || ri < MID) btr[nxt] = (uint8_t) bhi;
            }
            half * tmp = cur; cur = nxt_buf; nxt_buf = tmp;
            __syncthreads();
            if ((step & 63) == 63) renorm(cur);
        }
    };

    run_fwd(MID, -1);
    const int best_s = argmin_all(((STEPS & 1) == 0) ? s_h0 : s_h1);
    if (tid == 0) {
        int st = best_s;
        for (int step = STEPS - 1; step >= 0; --step) {
            const int ri = (step + MID) & (STEPS - 1);
            st = ((int) bt[(size_t) ri * S + st] << (O - k)) | (st >> k);
            if (ri == 0) break;
        }
        s_anchor = st;
    }
    __syncthreads();

    const int anchor = s_anchor;
    run_fwd(0, anchor);
    if (tid == 0) {
        int st = anchor;
        for (int step = STEPS - 1; step >= 0; --step) {
            s_syms[(STEPS - 1) - step] = (uint8_t) (st & 63);
            st = ((int) bt[(size_t) step * S + st] << (O - k)) | (st >> k);
        }
        uint32_t tmp_w[ROW_WORDS];
        for (int i = 0; i < ROW_WORDS; ++i) tmp_w[i] = 0u;
        for (int p = 0; p < STEPS; ++p) {
            const uint32_t sym = s_syms[p];
            const int bit = p * 6, wi = bit >> 5, sh = bit & 31;
            tmp_w[wi] |= sym << sh;
            if (sh > 26) tmp_w[(wi + 1 == ROW_WORDS) ? 0 : (wi + 1)] |= sym >> (32 - sh);
        }
        for (int i = 0; i < ROW_WORDS; ++i) bw_soa[i * 16 + r_loc] = tmp_w[i];
    }
#else
    (void) x_rot; (void) col_w; (void) d_row; (void) w_out; (void) bt_buf; (void) g_cost;
    (void) M; (void) K; (void) row_off; (void) blk_start; (void) blk_count;
#endif
}

__global__ void k_ait3v2_refit_scales(
        const float * __restrict__ x_rot,
        const float * __restrict__ col_w,
        const float * __restrict__ d_in,
        uint8_t * __restrict__ w_out,
        int M, int K,
        int exp_rows = 0, int cw_stride = 0) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    if (col_w) col_w += aitvl_exp_off(row, exp_rows, cw_stride);
    const int R = (K % 512 == 0) ? 512 : 256;
    const int n_blk = K / R, n_pairs = R / 2;
    const int row_words = (R == 512) ? 48 : 24, blk_b = 16 * row_words * 4;
    const int slab = row >> 4, r_loc = row & 15;
    const size_t pay_b = (size_t) n_blk * (size_t) blk_b;
    uint8_t * slab_ptr = w_out + (size_t) slab * (pay_b + 32u);
    half * d_row = reinterpret_cast<half *>(slab_ptr + pay_b);

    double num = 0.0, den = 0.0;
    for (int blk = 0; blk < n_blk; ++blk) {
        const uint32_t * bw_soa = reinterpret_cast<const uint32_t *>(slab_ptr + (size_t) blk * blk_b);
        for (int p = 0; p < n_pairs; ++p) {
            const int bit = p * 6, wi = bit >> 5, sh = bit & 31;
            const uint32_t lo = bw_soa[wi * 16 + r_loc];
            const uint32_t hi = bw_soa[((wi + 1 == row_words) ? 0 : (wi + 1)) * 16 + r_loc];
            const uint32_t s = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT3V2_MASK;
            const uint32_t pr = s * AIT3V2_K_MULT;
            const uint32_t dd = pr - 15u * ((pr >> 4) & 0x0F0F0F0Fu);
            const double q0 = (double) ((dd & 0xFFu) + ((dd >> 16) & 0xFFu)) - (double) AIT3V2_CENTRE;
            const double q1 = (double) (((dd >> 8) & 0xFFu) + (dd >> 24)) - (double) AIT3V2_CENTRE;
            const int i0 = blk * R + 2 * p, i1 = i0 + 1;
            const double w0 = col_w ? (double) col_w[i0] : 1.0;
            const double w1 = col_w ? (double) col_w[i1] : 1.0;
            num += w0 * q0 * (double) x_rot[(size_t) row * K + i0] + w1 * q1 * (double) x_rot[(size_t) row * K + i1];
            den += w0 * q0 * q0 + w1 * q1 * q1;
        }
    }
    const float fb = d_in[row];
    const float df = (den > 1e-18 && num > 0.0) ? (float) (num / den) : fb;
    half dh = __float2half_rn(df);
    const float dfh = __half2float(dh);
    d_row[r_loc] = (isfinite(dfh) && dfh > 0.0f) ? dh : __float2half_rn(fb);
}

// -------------------------------------------------------------------------------------------------
// 6. AIT35V2 GPU Seam-Free 2-Pass Tail-Biting Viterbi (V=2, k=7, L=22, S=32768, IH4_ALT, SOA-16)
// -------------------------------------------------------------------------------------------------
template <int RING_K>
__global__ void __launch_bounds__(256) k_ait35v2_enc_tb(
        const float * __restrict__ x_rot,
        const float * __restrict__ col_w,
        const float * __restrict__ d_row,
        uint8_t     * __restrict__ w_out,
        uint8_t     * __restrict__ bt_buf,
        half        * __restrict__ g_cost,
        int M, int K, int row_off, int blk_start, int blk_count, int legacy_u2 = 0,
        int exp_rows = 0, int cw_stride = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int L = AIT35V2_L_BITS, k = 7, O = L - k, S = 1 << O; // L=22, O=15, S=32768
    constexpr int STEPS = RING_K / 2, MID = STEPS / 2;
    constexpr int ROW_WORDS = (RING_K == 512) ? 56 : 28;
    constexpr int BLK_B     = 16 * ROW_WORDS * 4;
    constexpr uint32_t P_STEP = AIT35V2_K_MULT << O;
    const int n_blk = K / RING_K;
    const int job = blockIdx.x;
    const int row_loc = job / blk_count;
    const int blk = blk_start + (job - row_loc * blk_count);
    const int row = row_off + row_loc;
    if (row >= M || blk >= n_blk) return;
    const int tid = threadIdx.x;

    const float unit = d_row[row];
    const int slab = row >> 4, r_loc = row & 15;
    const size_t pay_b = (size_t) n_blk * (size_t) BLK_B;
    uint32_t * bw_soa = reinterpret_cast<uint32_t *>(w_out + (size_t) slab * (pay_b + 64u) + (size_t) blk * BLK_B);
    if (unit <= 1e-12f) {
        if (tid < ROW_WORDS) bw_soa[tid * 16 + r_loc] = 0u;
        return;
    }

    half * s_h0 = g_cost + (size_t) job * (size_t) 2 * S;
    half * s_h1 = s_h0 + S;
    __shared__ uint8_t s_syms[STEPS];
    __shared__ int s_anchor;
    __shared__ uint32_t s_min_key;
    __shared__ half s_min_val;
    __shared__ half s_wmin[8];
    __shared__ uint32_t s_wk[8];

    const float * xb = x_rot + (size_t) row * (size_t) K + (size_t) blk * RING_K;
    const float * cw = col_w ? (col_w + aitvl_exp_off(row, exp_rows, cw_stride) + (size_t) blk * RING_K) : nullptr;
    const float inv_u = 1.0f / unit;
    const float ec_scale = legacy_u2 ? (unit * unit) : (col_w ? 0.0625f : 0.25f);
    uint8_t * bt = bt_buf + (size_t) job * (size_t) STEPS * (size_t) S;

    auto argmin_all = [&](const half * cur) -> int {
        uint32_t best = 0x7C00FFFFu;
        for (int s = tid; s < S; s += 256) {
            const uint32_t key = ((uint32_t) __half_as_ushort(cur[s]) << 16) | (uint32_t) s;
            if (key < best) best = key;
        }
        best = __reduce_min_sync(0xFFFFFFFFu, best);
        if ((tid & 31) == 0) s_wk[tid >> 5] = best;
        __syncthreads();
        if (tid < 32) {
            uint32_t v = (tid < 8) ? s_wk[tid] : 0x7C00FFFFu;
            v = __reduce_min_sync(0xFFFFFFFFu, v);
            if (tid == 0) s_min_key = v;
        }
        __syncthreads();
        return (int) (s_min_key & 0xFFFFu);
    };
    auto renorm = [&](half * cur) {
        uint32_t best = 0x7C00u;
        for (int s = tid; s < S; s += 256) {
            const uint32_t v = (uint32_t) __half_as_ushort(cur[s]);
            if (v < best) best = v;
        }
        best = __reduce_min_sync(0xFFFFFFFFu, best);
        if ((tid & 31) == 0) s_wmin[tid >> 5] = __ushort_as_half((uint16_t) best);
        __syncthreads();
        if (tid < 32) {
            uint32_t v = (tid < 8) ? (uint32_t) __half_as_ushort(s_wmin[tid]) : 0x7C00u;
            v = __reduce_min_sync(0xFFFFFFFFu, v);
            if (tid == 0) s_min_val = __ushort_as_half((uint16_t) v);
        }
        __syncthreads();
        const float mv = __half2float(s_min_val);
        for (int s = tid; s < S; s += 256) cur[s] = __float2half(__half2float(cur[s]) - mv);
        __syncthreads();
    };
    auto run_fwd = [&](int roll, int pre_state) {
        half * cur = s_h0, * nxt_buf = s_h1;
        for (int step = 0; step < STEPS; ++step) {
            const int ri = (step + roll) & (STEPS - 1);
            const int p  = (STEPS - 1) - ri;
            const float tx0 = xb[2 * p + 0] * inv_u + AIT35V2_CENTRE;
            const float tx1 = xb[2 * p + 1] * inv_u + AIT35V2_CENTRE;
            const float w0  = cw ? cw[2 * p + 0] : 1.0f;
            const float w1  = cw ? cw[2 * p + 1] : 1.0f;
            uint8_t * btr = bt + (size_t) ri * S;
            for (int nxt = tid; nxt < S; nxt += 256) {
                const int base = nxt >> k;
                uint32_t prod = (uint32_t) nxt * AIT35V2_K_MULT;
                float best = 1e30f; int bhi = 0;
                #pragma unroll 4
                for (int hi = 0; hi < 128; ++hi) {
                    const int prev = (hi << (O - k)) | base;
                    float q0, q1;
                    dev_ih4_alt_q01(prod, q0, q1);
                    prod += P_STEP;
                    const float d0 = tx0 - q0, d1 = tx1 - q1;
                    const float ec = (w0 * d0 * d0 + w1 * d1 * d1) * ec_scale;
                    const float m = (step == 0)
                        ? ((pre_state < 0 || prev == pre_state) ? ec : 60000.0f)
                        : (__half2float(cur[prev]) + ec);
                    if (m < best) { best = m; bhi = hi; }
                }
                nxt_buf[nxt] = __float2half(fminf(best, 60000.0f));
                if (pre_state >= 0 || ri < MID) btr[nxt] = (uint8_t) bhi;
            }
            half * tmp = cur; cur = nxt_buf; nxt_buf = tmp;
            __syncthreads();
            if ((step & 63) == 63) renorm(cur);
        }
    };

    run_fwd(MID, -1);
    const int best_s = argmin_all(((STEPS & 1) == 0) ? s_h0 : s_h1);
    if (tid == 0) {
        int st = best_s;
        for (int step = STEPS - 1; step >= 0; --step) {
            const int ri = (step + MID) & (STEPS - 1);
            st = ((int) bt[(size_t) ri * S + st] << (O - k)) | (st >> k);
            if (ri == 0) break;
        }
        s_anchor = st;
    }
    __syncthreads();

    const int anchor = s_anchor;
    run_fwd(0, anchor);
    if (tid == 0) {
        int st = anchor;
        for (int step = STEPS - 1; step >= 0; --step) {
            s_syms[(STEPS - 1) - step] = (uint8_t) (st & 127);
            st = ((int) bt[(size_t) step * S + st] << (O - k)) | (st >> k);
        }
        uint32_t tmp_w[ROW_WORDS];
        for (int i = 0; i < ROW_WORDS; ++i) tmp_w[i] = 0u;
        for (int p = 0; p < STEPS; ++p) {
            const uint32_t sym = s_syms[p];
            const int bit = p * 7, wi = bit >> 5, sh = bit & 31;
            tmp_w[wi] |= sym << sh;
            if (sh > 25) tmp_w[(wi + 1 == ROW_WORDS) ? 0 : (wi + 1)] |= sym >> (32 - sh);
        }
        for (int i = 0; i < ROW_WORDS; ++i) bw_soa[i * 16 + r_loc] = tmp_w[i];
    }
#else
    (void) x_rot; (void) col_w; (void) d_row; (void) w_out; (void) bt_buf; (void) g_cost;
    (void) M; (void) K; (void) row_off; (void) blk_start; (void) blk_count;
#endif
}

__global__ void k_ait35v2_refit_scales(
        const float * __restrict__ x_rot,
        const float * __restrict__ col_w,
        const float * __restrict__ d_in,
        uint8_t * __restrict__ w_out,
        int M, int K,
        int exp_rows = 0, int cw_stride = 0) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    if (col_w) col_w += aitvl_exp_off(row, exp_rows, cw_stride);
    const int R = (K % 512 == 0) ? 512 : 256;
    const int n_blk = K / R, n_pairs = R / 2;
    const int row_words = (R == 512) ? 56 : 28, blk_b = 16 * row_words * 4;
    const int slab = row >> 4, r_loc = row & 15;
    const size_t pay_b = (size_t) n_blk * (size_t) blk_b;
    uint8_t * slab_ptr = w_out + (size_t) slab * (pay_b + 64u);
    float * d_row = reinterpret_cast<float *>(slab_ptr + pay_b);

    double num = 0.0, den = 0.0;
    for (int blk = 0; blk < n_blk; ++blk) {
        const uint32_t * bw_soa = reinterpret_cast<const uint32_t *>(slab_ptr + (size_t) blk * blk_b);
        for (int p = 0; p < n_pairs; ++p) {
            const int bit = p * 7, wi = bit >> 5, sh = bit & 31;
            const uint32_t lo = bw_soa[wi * 16 + r_loc];
            const uint32_t hi = bw_soa[((wi + 1 == row_words) ? 0 : (wi + 1)) * 16 + r_loc];
            const uint32_t s = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT35V2_MASK;
            const uint32_t pr = s * AIT35V2_K_MULT;
            const uint32_t dd = pr - 15u * ((pr >> 4) & 0x0F0F0F0Fu);
            const double q0 = (double) ((dd & 0xFFu) + ((dd >> 16) & 0xFFu)) - (double) AIT35V2_CENTRE;
            const double q1 = (double) (((dd >> 8) & 0xFFu) + (dd >> 24)) - (double) AIT35V2_CENTRE;
            const int i0 = blk * R + 2 * p, i1 = i0 + 1;
            const double w0 = col_w ? (double) col_w[i0] : 1.0;
            const double w1 = col_w ? (double) col_w[i1] : 1.0;
            num += w0 * q0 * (double) x_rot[(size_t) row * K + i0] + w1 * q1 * (double) x_rot[(size_t) row * K + i1];
            den += w0 * q0 * q0 + w1 * q1 * q1;
        }
    }
    const float fb = d_in[row];
    d_row[r_loc] = (den > 1e-18 && num > 0.0) ? (float) (num / den) : fb;
}

// -------------------------------------------------------------------------------------------------
// 7. AIT25V2 GPU Seam-Free 2-Pass Tail-Biting Viterbi (V=2, k=5, L=20, S=32768, IH4_ALT, SOA-16)
// -------------------------------------------------------------------------------------------------
template <int R>
__global__ void __launch_bounds__(256) k_ait25v2_enc_tb(
        const float * __restrict__ x_rot,
        const float * __restrict__ col_w,
        const float * __restrict__ d_in,
        uint8_t     * __restrict__ w_out,
        uint8_t     * __restrict__ bt_buf,
        half        * __restrict__ g_cost,
        int M, int K, int row_off, int blk_off, int blk_chunk, int legacy_u2 = 0,
        int exp_rows = 0, int cw_stride = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int L = AIT25V2_L_BITS, k = 5, O = L - k, S = 1 << O; // L=20, O=15, S=32768
    constexpr int STEPS = R / 2, MID = STEPS / 2;
    constexpr int ROW_WORDS = (R == 512) ? 40 : 20, BLKB = 16 * ROW_WORDS * 4;
    constexpr uint32_t P_STEP = AIT25V2_K_MULT << O;

    const int job = blockIdx.x;
    const int lr  = job / blk_chunk;
    const int lb  = job - lr * blk_chunk;
    const int row = row_off + lr;
    const int blk = blk_off + lb;
    const int n_blk = K / R;
    if (row >= M || blk >= n_blk) return;

    const int tid = threadIdx.x;
    const float unit = d_in[row];
    const size_t pay_b = (size_t) n_blk * BLKB;
    const int slab = row >> 4, r_loc = row & 15;
    uint8_t * slab_ptr = w_out + (size_t) slab * (pay_b + 64u);
    uint32_t * bw_soa = reinterpret_cast<uint32_t *>(slab_ptr + (size_t) blk * BLKB);
    if (unit <= 1e-12f) {
        if (tid < ROW_WORDS) bw_soa[tid * 16 + r_loc] = 0u;
        return;
    }
    const float inv_u = 1.0f / unit;
    const float ec_scale = legacy_u2 ? (unit * unit) : (col_w ? 0.0625f : 0.25f);

    half * s_h0 = g_cost + (size_t) job * 2u * S;
    half * s_h1 = s_h0 + S;
    __shared__ uint8_t s_syms[STEPS];
    __shared__ int s_anchor;
    __shared__ uint32_t s_min_key;
    __shared__ half s_min_val;
    __shared__ half s_wmin[8];
    __shared__ uint32_t s_wk[8];

    const float * xb = x_rot + (size_t) row * K + (size_t) blk * R;
    const float * cw = col_w ? (col_w + aitvl_exp_off(row, exp_rows, cw_stride) + (size_t) blk * R) : nullptr;
    uint8_t * bt = bt_buf + (size_t) job * (size_t) STEPS * S;

    auto argmin_all = [&](const half * cur) -> int {
        uint32_t best = 0x7C00FFFFu;
        for (int s = tid; s < S; s += 256) {
            const uint32_t key = ((uint32_t) __half_as_ushort(cur[s]) << 16) | (uint32_t) s;
            if (key < best) best = key;
        }
        best = __reduce_min_sync(0xFFFFFFFFu, best);
        if ((tid & 31) == 0) s_wk[tid >> 5] = best;
        __syncthreads();
        if (tid < 32) {
            uint32_t v = (tid < 8) ? s_wk[tid] : 0x7C00FFFFu;
            v = __reduce_min_sync(0xFFFFFFFFu, v);
            if (tid == 0) s_min_key = v;
        }
        __syncthreads();
        return (int) (s_min_key & 0xFFFFu);
    };
    auto renorm = [&](half * cur) {
        uint32_t best = 0x7C00u;
        for (int s = tid; s < S; s += 256) {
            const uint32_t v = (uint32_t) __half_as_ushort(cur[s]);
            if (v < best) best = v;
        }
        best = __reduce_min_sync(0xFFFFFFFFu, best);
        if ((tid & 31) == 0) s_wmin[tid >> 5] = __ushort_as_half((uint16_t) best);
        __syncthreads();
        if (tid < 32) {
            uint32_t v = (tid < 8) ? (uint32_t) __half_as_ushort(s_wmin[tid]) : 0x7C00u;
            v = __reduce_min_sync(0xFFFFFFFFu, v);
            if (tid == 0) s_min_val = __ushort_as_half((uint16_t) v);
        }
        __syncthreads();
        const float mv = __half2float(s_min_val);
        for (int s = tid; s < S; s += 256) cur[s] = __float2half(__half2float(cur[s]) - mv);
        __syncthreads();
    };
    auto run_fwd = [&](int roll, int pre_state) {
        half * cur = s_h0, * nxt_buf = s_h1;
        for (int step = 0; step < STEPS; ++step) {
            const int ri = (step + roll) & (STEPS - 1);
            const int p  = (STEPS - 1) - ri;
            const float tx0 = xb[2 * p + 0] * inv_u + AIT25V2_CENTRE;
            const float tx1 = xb[2 * p + 1] * inv_u + AIT25V2_CENTRE;
            const float w0  = cw ? cw[2 * p + 0] : 1.0f;
            const float w1  = cw ? cw[2 * p + 1] : 1.0f;
            uint8_t * btr = bt + (size_t) ri * S;
            for (int nxt = tid; nxt < S; nxt += 256) {
                const int base = nxt >> k;
                uint32_t prod = (uint32_t) nxt * AIT25V2_K_MULT;
                float best = 1e30f; int bhi = 0;
                #pragma unroll 4
                for (int hi = 0; hi < 32; ++hi) {
                    const int prev = (hi << (O - k)) | base;
                    const uint32_t d = prod - 15u * ((prod >> 4) & 0x0F0F0F0Fu);
                    prod += P_STEP;
                    const float d0 = tx0 - (float) ((d & 0xFFu) + ((d >> 16) & 0xFFu));
                    const float d1 = tx1 - (float) (((d >> 8) & 0xFFu) + (d >> 24));
                    const float ec = (w0 * d0 * d0 + w1 * d1 * d1) * ec_scale;
                    const float m = (step == 0)
                        ? ((pre_state < 0 || prev == pre_state) ? ec : 60000.0f)
                        : (__half2float(cur[prev]) + ec);
                    if (m < best) { best = m; bhi = hi; }
                }
                nxt_buf[nxt] = __float2half(fminf(best, 60000.0f));
                if (pre_state >= 0 || ri < MID) btr[nxt] = (uint8_t) bhi;
            }
            half * tmp = cur; cur = nxt_buf; nxt_buf = tmp;
            __syncthreads();
            if ((step & 63) == 63) renorm(cur);
        }
    };

    run_fwd(MID, -1);
    const int best_s = argmin_all(((STEPS & 1) == 0) ? s_h0 : s_h1);
    if (tid == 0) {
        int st = best_s;
        for (int step = STEPS - 1; step >= 0; --step) {
            const int ri = (step + MID) & (STEPS - 1);
            st = ((int) bt[(size_t) ri * S + st] << (O - k)) | (st >> k);
            if (ri == 0) break;
        }
        s_anchor = st;
    }
    __syncthreads();
    const int anchor = s_anchor;
    run_fwd(0, anchor);
    if (tid == 0) {
        int st = anchor;
        for (int step = STEPS - 1; step >= 0; --step) {
            s_syms[(STEPS - 1) - step] = (uint8_t) (st & 31);
            st = ((int) bt[(size_t) step * S + st] << (O - k)) | (st >> k);
        }
        uint32_t tmp_w[ROW_WORDS];
        for (int i = 0; i < ROW_WORDS; ++i) tmp_w[i] = 0u;
        for (int p = 0; p < STEPS; ++p) {
            const uint32_t sym = s_syms[p];
            const int bit = p * 5, wi = bit >> 5, sh = bit & 31;
            tmp_w[wi] |= sym << sh;
            if (sh > 27) tmp_w[(wi + 1 == ROW_WORDS) ? 0 : (wi + 1)] |= sym >> (32 - sh);
        }
        for (int i = 0; i < ROW_WORDS; ++i) bw_soa[i * 16 + r_loc] = tmp_w[i];
    }
#else
    (void) x_rot; (void) col_w; (void) d_in; (void) w_out; (void) bt_buf; (void) g_cost;
    (void) M; (void) K; (void) row_off; (void) blk_off; (void) blk_chunk;
#endif
}

__global__ void k_ait25v2_refit_scales(
        const float * __restrict__ x_rot,
        const float * __restrict__ col_w,
        const float * __restrict__ d_in,
        uint8_t * __restrict__ w_out,
        int M, int K,
        int exp_rows = 0, int cw_stride = 0) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
    if (col_w) col_w += aitvl_exp_off(row, exp_rows, cw_stride);
    const int R = (K % 512 == 0) ? 512 : 256;
    const int n_blk = K / R, n_pairs = R / 2;
    const int row_words = (R == 512) ? 40 : 20, blk_b = 16 * row_words * 4;
    const int slab = row >> 4, r_loc = row & 15;
    const size_t pay_b = (size_t) n_blk * (size_t) blk_b;
    uint8_t * slab_ptr = w_out + (size_t) slab * (pay_b + 64u);
    float * d_row = reinterpret_cast<float *>(slab_ptr + pay_b);

    double num = 0.0, den = 0.0;
    for (int blk = 0; blk < n_blk; ++blk) {
        const uint32_t * bw_soa = reinterpret_cast<const uint32_t *>(slab_ptr + (size_t) blk * blk_b);
        for (int p = 0; p < n_pairs; ++p) {
            const int bit = p * 5, wi = bit >> 5, sh = bit & 31;
            const uint32_t lo = bw_soa[wi * 16 + r_loc];
            const uint32_t hi = bw_soa[((wi + 1 == row_words) ? 0 : (wi + 1)) * 16 + r_loc];
            const uint32_t s = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT25V2_MASK;
            const uint32_t pr = s * AIT25V2_K_MULT;
            const uint32_t dd = pr - 15u * ((pr >> 4) & 0x0F0F0F0Fu);
            const double q0 = (double) ((dd & 0xFFu) + ((dd >> 16) & 0xFFu)) - (double) AIT25V2_CENTRE;
            const double q1 = (double) (((dd >> 8) & 0xFFu) + (dd >> 24)) - (double) AIT25V2_CENTRE;
            const int i0 = blk * R + 2 * p, i1 = i0 + 1;
            const double w0 = col_w ? (double) col_w[i0] : 1.0;
            const double w1 = col_w ? (double) col_w[i1] : 1.0;
            num += w0 * q0 * (double) x_rot[(size_t) row * K + i0] + w1 * q1 * (double) x_rot[(size_t) row * K + i1];
            den += w0 * q0 * q0 + w1 * q1 * q1;
        }
    }
    const float fb = d_in[row];
    d_row[r_loc] = (den > 1e-18 && num > 0.0) ? (float) (num / den) : fb;
}

// Unified warp-broadcast __shfl_sync DP tail-biting Viterbi for v2 codecs (bit-identical to scalar):
// 1 warp per base = nxt >> K_BITS; loads each predecessor cur[(hi << (O - K_BITS)) | base] ONCE
// across all 32 lanes (32x fewer HBM/L2 loads for k=5, 64x for k=6, 128x for k=7) with 100% coalesced
// writes to nxt_buf[nxt] and btr[nxt].
template <int RING_K, int L_BITS, int K_BITS, uint32_t K_MULT, int SCALE_META_BYTES>
__global__ void __launch_bounds__(256) k_aitv2_enc_tb_warp(
        const float * __restrict__ x_rot,
        const float * __restrict__ col_w,
        const float * __restrict__ d_row,
        uint8_t     * __restrict__ w_out,
        uint8_t     * __restrict__ bt_buf,
        half        * __restrict__ g_cost,
        int M, int K, int row_off, int blk_start, int blk_count, float centre, int legacy_u2 = 0,
        int exp_rows = 0, int cw_stride = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int O = L_BITS - K_BITS;          // 15
    constexpr int S = 1 << O;                   // 32768
    constexpr int N_HI = 1 << K_BITS;           // 32, 64, 128
    constexpr int N_BASE = S >> K_BITS;         // 1024, 512, 256
    constexpr int M_PER_LANE = N_HI >> 5;       // 1, 2, 4
    constexpr int STEPS = RING_K / 2, MID = STEPS / 2;
    constexpr int ROW_WORDS = (STEPS * K_BITS + 31) / 32; // 40/20, 48/24, 56/28
    constexpr int BLK_B = 16 * ROW_WORDS * 4;
    constexpr uint32_t P_STEP = K_MULT << O;
    constexpr uint32_t SYM_MASK = (uint32_t) (N_HI - 1);

    const int n_blk = K / RING_K;
    const int job = blockIdx.x;
    const int row_loc = job / blk_count;
    const int blk = blk_start + (job - row_loc * blk_count);
    const int row = row_off + row_loc;
    if (row >= M || blk >= n_blk) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    const float unit = d_row[row];
    const int slab = row >> 4, r_loc = row & 15;
    const size_t pay_b = (size_t) n_blk * (size_t) BLK_B;
    uint32_t * bw_soa = reinterpret_cast<uint32_t *>(w_out + (size_t) slab * (pay_b + (size_t) SCALE_META_BYTES) + (size_t) blk * BLK_B);
    if (unit <= 1e-12f) {
        if (tid < ROW_WORDS) bw_soa[tid * 16 + r_loc] = 0u;
        return;
    }

    half * s_h0 = g_cost + (size_t) job * (size_t) 2 * S;
    half * s_h1 = s_h0 + S;
    __shared__ uint8_t s_syms[STEPS];
    __shared__ int s_anchor;
    __shared__ uint32_t s_min_key;
    __shared__ half s_min_val;
    __shared__ half s_wmin[8];
    __shared__ uint32_t s_wk[8];

    const float * xb = x_rot + (size_t) row * (size_t) K + (size_t) blk * RING_K;
    const float * cw = col_w ? (col_w + aitvl_exp_off(row, exp_rows, cw_stride) + (size_t) blk * RING_K) : nullptr;
    const float inv_u = 1.0f / unit;
    const float ec_scale = legacy_u2 ? (unit * unit) : (col_w ? 0.0625f : 0.25f);
    uint8_t * bt = bt_buf + (size_t) job * (size_t) STEPS * (size_t) S;

    auto argmin_all = [&](const half * cur) -> int {
        uint32_t best = 0x7C00FFFFu;
        for (int s = tid; s < S; s += 256) {
            const uint32_t key = ((uint32_t) __half_as_ushort(cur[s]) << 16) | (uint32_t) s;
            if (key < best) best = key;
        }
        best = __reduce_min_sync(0xFFFFFFFFu, best);
        if (lane == 0) s_wk[warp] = best;
        __syncthreads();
        if (tid < 32) {
            uint32_t v = (tid < 8) ? s_wk[tid] : 0x7C00FFFFu;
            v = __reduce_min_sync(0xFFFFFFFFu, v);
            if (tid == 0) s_min_key = v;
        }
        __syncthreads();
        return (int) (s_min_key & 0xFFFFu);
    };
    auto renorm = [&](half * cur) {
        uint32_t best = 0x7C00u;
        for (int s = tid; s < S; s += 256) {
            const uint32_t v = (uint32_t) __half_as_ushort(cur[s]);
            if (v < best) best = v;
        }
        best = __reduce_min_sync(0xFFFFFFFFu, best);
        if (lane == 0) s_wmin[warp] = __ushort_as_half((uint16_t) best);
        __syncthreads();
        if (tid < 32) {
            uint32_t v = (tid < 8) ? (uint32_t) __half_as_ushort(s_wmin[tid]) : 0x7C00u;
            v = __reduce_min_sync(0xFFFFFFFFu, v);
            if (tid == 0) s_min_val = __ushort_as_half((uint16_t) v);
        }
        __syncthreads();
        const float mv = __half2float(s_min_val);
        for (int s = tid; s < S; s += 256) cur[s] = __float2half(__half2float(cur[s]) - mv);
        __syncthreads();
    };
    auto run_fwd = [&](int roll, int pre_state) {
        half * cur = s_h0, * nxt_buf = s_h1;
        for (int step = 0; step < STEPS; ++step) {
            const int ri = (step + roll) & (STEPS - 1);
            const int p  = (STEPS - 1) - ri;
            const float tx0 = xb[2 * p + 0] * inv_u + centre;
            const float tx1 = xb[2 * p + 1] * inv_u + centre;
            const float w0  = cw ? cw[2 * p + 0] : 1.0f;
            const float w1  = cw ? cw[2 * p + 1] : 1.0f;
            const bool write_bt = (pre_state >= 0 || ri < MID);
            uint8_t * btr = bt + (size_t) ri * S;
            for (int base = warp; base < N_BASE; base += 8) {
                float best0 = 1e30f, best1 = 1e30f, best2 = 1e30f, best3 = 1e30f;
                int   bhi0  = 0,     bhi1  = 0,     bhi2  = 0,     bhi3  = 0;
                const int n0 = (base << K_BITS) | lane;
                uint32_t prod0 = (uint32_t) n0 * K_MULT;
                uint32_t prod1 = (uint32_t) (n0 + 32) * K_MULT;
                uint32_t prod2 = (uint32_t) (n0 + 64) * K_MULT;
                uint32_t prod3 = (uint32_t) (n0 + 96) * K_MULT;

                if (step == 0) {
                    #pragma unroll 1
                    for (int hi = 0; hi < N_HI; ++hi) {
                        const int prev = (hi << (O - K_BITS)) | base;
                        const bool valid = (pre_state < 0 || prev == pre_state);
                        {
                            float q0, q1; dev_ih4_alt_q01(prod0, q0, q1); prod0 += P_STEP;
                            const float d0 = tx0 - q0, d1 = tx1 - q1;
                            const float m = valid ? (w0 * d0 * d0 + w1 * d1 * d1) * ec_scale : 60000.0f;
                            if (m < best0) { best0 = m; bhi0 = hi; }
                        }
                        if constexpr (M_PER_LANE >= 2) {
                            float q0, q1; dev_ih4_alt_q01(prod1, q0, q1); prod1 += P_STEP;
                            const float d0 = tx0 - q0, d1 = tx1 - q1;
                            const float m = valid ? (w0 * d0 * d0 + w1 * d1 * d1) * ec_scale : 60000.0f;
                            if (m < best1) { best1 = m; bhi1 = hi; }
                        }
                        if constexpr (M_PER_LANE >= 4) {
                            {
                                float q0, q1; dev_ih4_alt_q01(prod2, q0, q1); prod2 += P_STEP;
                                const float d0 = tx0 - q0, d1 = tx1 - q1;
                                const float m = valid ? (w0 * d0 * d0 + w1 * d1 * d1) * ec_scale : 60000.0f;
                                if (m < best2) { best2 = m; bhi2 = hi; }
                            }
                            {
                                float q0, q1; dev_ih4_alt_q01(prod3, q0, q1); prod3 += P_STEP;
                                const float d0 = tx0 - q0, d1 = tx1 - q1;
                                const float m = valid ? (w0 * d0 * d0 + w1 * d1 * d1) * ec_scale : 60000.0f;
                                if (m < best3) { best3 = m; bhi3 = hi; }
                            }
                        }
                    }
                } else {
                    for (int hi0 = 0; hi0 < N_HI; hi0 += 32) {
                        const int prev_load = ((hi0 + lane) << (O - K_BITS)) | base;
                        const float pc_load = __half2float(cur[prev_load]);
                        #pragma unroll 4
                        for (int h = 0; h < 32; ++h) {
                            const int hi = hi0 + h;
                            const float pc = __shfl_sync(0xFFFFFFFFu, pc_load, h);
                            {
                                float q0, q1; dev_ih4_alt_q01(prod0, q0, q1); prod0 += P_STEP;
                                const float d0 = tx0 - q0, d1 = tx1 - q1;
                                const float m = pc + (w0 * d0 * d0 + w1 * d1 * d1) * ec_scale;
                                if (m < best0) { best0 = m; bhi0 = hi; }
                            }
                            if constexpr (M_PER_LANE >= 2) {
                                float q0, q1; dev_ih4_alt_q01(prod1, q0, q1); prod1 += P_STEP;
                                const float d0 = tx0 - q0, d1 = tx1 - q1;
                                const float m = pc + (w0 * d0 * d0 + w1 * d1 * d1) * ec_scale;
                                if (m < best1) { best1 = m; bhi1 = hi; }
                            }
                            if constexpr (M_PER_LANE >= 4) {
                                {
                                    float q0, q1; dev_ih4_alt_q01(prod2, q0, q1); prod2 += P_STEP;
                                    const float d0 = tx0 - q0, d1 = tx1 - q1;
                                    const float m = pc + (w0 * d0 * d0 + w1 * d1 * d1) * ec_scale;
                                    if (m < best2) { best2 = m; bhi2 = hi; }
                                }
                                {
                                    float q0, q1; dev_ih4_alt_q01(prod3, q0, q1); prod3 += P_STEP;
                                    const float d0 = tx0 - q0, d1 = tx1 - q1;
                                    const float m = pc + (w0 * d0 * d0 + w1 * d1 * d1) * ec_scale;
                                    if (m < best3) { best3 = m; bhi3 = hi; }
                                }
                            }
                        }
                    }
                }
                nxt_buf[n0] = __float2half(fminf(best0, 60000.0f));
                if (write_bt) btr[n0] = (uint8_t) bhi0;
                if constexpr (M_PER_LANE >= 2) {
                    nxt_buf[n0 + 32] = __float2half(fminf(best1, 60000.0f));
                    if (write_bt) btr[n0 + 32] = (uint8_t) bhi1;
                }
                if constexpr (M_PER_LANE >= 4) {
                    nxt_buf[n0 + 64] = __float2half(fminf(best2, 60000.0f));
                    nxt_buf[n0 + 96] = __float2half(fminf(best3, 60000.0f));
                    if (write_bt) { btr[n0 + 64] = (uint8_t) bhi2; btr[n0 + 96] = (uint8_t) bhi3; }
                }
            }
            half * tmp = cur; cur = nxt_buf; nxt_buf = tmp;
            __syncthreads();
            if ((step & 63) == 63) renorm(cur);
        }
    };

    run_fwd(MID, -1);
    const int best_s = argmin_all(((STEPS & 1) == 0) ? s_h0 : s_h1);
    if (tid == 0) {
        int st = best_s;
        for (int step = STEPS - 1; step >= 0; --step) {
            const int ri = (step + MID) & (STEPS - 1);
            st = ((int) bt[(size_t) ri * S + st] << (O - K_BITS)) | (st >> K_BITS);
            if (ri == 0) break;
        }
        s_anchor = st;
    }
    __syncthreads();

    const int anchor = s_anchor;
    run_fwd(0, anchor);
    if (tid == 0) {
        int st = anchor;
        for (int step = STEPS - 1; step >= 0; --step) {
            s_syms[(STEPS - 1) - step] = (uint8_t) (st & (int) SYM_MASK);
            st = ((int) bt[(size_t) step * S + st] << (O - K_BITS)) | (st >> K_BITS);
        }
        static_assert(STEPS * K_BITS == ROW_WORDS * 32, "ring payload must fill exact ROW_WORDS");
        for (int wi = 0; wi < ROW_WORDS; ++wi) {
            const int bit_lo = wi * 32;
            const int p0 = bit_lo / K_BITS;
            const int p1 = (bit_lo + 31) / K_BITS;
            uint32_t word = 0u;
            #pragma unroll 1
            for (int p = p0; p <= p1; ++p) {
                const uint32_t sym = (uint32_t) s_syms[p];
                const int rel = p * K_BITS - bit_lo;
                if (rel >= 0) word |= sym << rel;
                else          word |= sym >> (-rel);
            }
            bw_soa[wi * 16 + r_loc] = word;
        }
    }
#else
    (void) x_rot; (void) col_w; (void) d_row; (void) w_out; (void) bt_buf; (void) g_cost;
    (void) M; (void) K; (void) row_off; (void) blk_start; (void) blk_count; (void) centre;
#endif
}

// Fast exact S=32768 tail-biting Viterbi for v2 formats (AIT25V2 / AIT3V2 / AIT35V2):
//   - Zero-IMAD exact IH4_ALT decoding: (p & 0x0F0F0F0F) + ((p >> 4) & 0x0F0F0F0F)
//   - Precomputed per-step FP32 64x64 SMEM emission LUT (16 KiB, 0 rounding error, outlier-safe)
//   - Evict-first streaming stores (st.global.cs.u8) on 8 MiB/job backpointers to keep g_cost in L2
//   - 2-base ILP per warp for k=5 (AIT25V2) to hide LDS latency
//   - Symmetric truncated Pass 1 (P1_HALF before + P1_HALF after ri=0; default 64+64 -> <0.32% dMSE)
//   - Cooperative multi-CTA split across G in {1,4,8,16} to saturate all SMs on br=16 has_full_U slices
// Kill switch: AMP_AITVL_V2_EXACT=1 restores legacy k_aitv2_enc_tb_warp.
static __device__ __forceinline__ int aitv2_ih4_alt_idx64(uint32_t prod) {
    const uint32_t s = (prod & 0x0F0F0F0Fu) + ((prod >> 4) & 0x0F0F0F0Fu);
    const uint32_t q = s + (s >> 16);
    return (int) ((q & 0x3Fu) | ((q >> 2) & 0xFC0u));
}

static __device__ __forceinline__ void aitv2_st_cs_u8(uint8_t * ptr, uint8_t val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("st.global.cs.u8 [%0], %1;" :: "l"(ptr), "h"((uint16_t) val));
#else
    *ptr = val;
#endif
}

template <int RING_K, int L_BITS, int K_BITS, uint32_t K_MULT, int SCALE_META_BYTES, int P1_HALF, int G, int BLOCK_SZ = 512>
__global__ void __launch_bounds__(BLOCK_SZ) k_aitv2_enc_tb_fast(
        const float * __restrict__ x_rot,
        const float * __restrict__ col_w,
        const float * __restrict__ d_row,
        uint8_t     * __restrict__ w_out,
        uint8_t     * __restrict__ bt_buf,
        half        * __restrict__ g_cost,
        uint32_t    * __restrict__ g_bar_cnt,
        uint32_t    * __restrict__ g_bar_gen,
        uint32_t    * __restrict__ g_shared_min,
        int         * __restrict__ g_anchor,
        int M, int K, int row_off, int blk_start, int blk_count, float centre, int legacy_u2 = 0,
        int exp_rows = 0, int cw_stride = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int O = L_BITS - K_BITS;          // 15
    constexpr int S = 1 << O;                   // 32768
    constexpr int N_HI = 1 << K_BITS;           // 32, 64, 128
    constexpr int N_BASE = S >> K_BITS;         // 1024, 512, 256
    constexpr int M_PER_LANE = N_HI >> 5;       // 1, 2, 4
    constexpr int STEPS = RING_K / 2;           // 256 or 128
    constexpr int ROW_WORDS = (STEPS * K_BITS + 31) / 32;
    constexpr int BLK_B = 16 * ROW_WORDS * 4;
    constexpr uint32_t P_STEP = K_MULT << O;
    constexpr uint32_t SYM_MASK = (uint32_t) (N_HI - 1);
    constexpr int N_WARPS = BLOCK_SZ / 32;
    constexpr int P1_EFF = (P1_HALF * 2 > STEPS) ? (STEPS / 2) : P1_HALF;
    constexpr int P1_TOT = P1_EFF * 2;
    static_assert(G == 1 || G == 4 || G == 8 || G == 16, "G must be 1, 4, 8, or 16");
    static_assert((S % G) == 0, "S must be divisible by G");

    const int n_blk = K / RING_K;
    const int job = (G == 1) ? blockIdx.x : (blockIdx.x / G);
    const int grp = (G == 1) ? 0 : (blockIdx.x % G);
    const int row_loc = job / blk_count;
    const int blk = blk_start + (job - row_loc * blk_count);
    const int row = row_off + row_loc;
    if (row >= M || blk >= n_blk) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float unit = d_row[row];
    const int slab = row >> 4, r_loc = row & 15;
    const size_t pay_b = (size_t) n_blk * (size_t) BLK_B;
    uint32_t * bw_soa = reinterpret_cast<uint32_t *>(w_out + (size_t) slab * (pay_b + (size_t) SCALE_META_BYTES) + (size_t) blk * BLK_B);
    // Uniform across all G CTAs of this job -> zero deadlock risk.
    if (unit <= 1e-12f) {
        if (grp == 0 && tid < ROW_WORDS) bw_soa[tid * 16 + r_loc] = 0u;
        return;
    }

    half * s_h0 = g_cost + (size_t) job * (size_t) 2 * S;
    half * s_h1 = s_h0 + S;
    uint8_t * bt = bt_buf + (size_t) job * (size_t) STEPS * (size_t) S;
    const float * xb = x_rot + (size_t) row * (size_t) K + (size_t) blk * RING_K;
    const float * cw = col_w ? (col_w + aitvl_exp_off(row, exp_rows, cw_stride) + (size_t) blk * RING_K) : nullptr;
    const float inv_u = 1.0f / unit;
    const float ec_scale = legacy_u2 ? (unit * unit) : (col_w ? 0.0625f : 0.25f);

    __shared__ float s_err0[64];
    __shared__ float s_err1[64];
    __shared__ float s_e01_f[4096];
    __shared__ uint8_t s_syms[STEPS];
    __shared__ uint32_t s_wk[N_WARPS];
    __shared__ uint32_t s_min_key;
    __shared__ uint32_t s_min_val_u;

    uint32_t local_gen = 0u;
    auto sync_job = [&]() {
        if constexpr (G > 1) ait2v_row_barrier(g_bar_cnt, g_bar_gen, job, G, local_gen);
        else __syncthreads();
    };

    auto run_fwd = [&](int roll, int n_steps, int pre_state, int bt_from_step) {
        half * cur = s_h0, * nxt_buf = s_h1;
        for (int step = 0; step < n_steps; ++step) {
            const int ri = (step + roll) & (STEPS - 1);
            const int p  = (STEPS - 1) - ri;
            const float tx0 = xb[2 * p + 0] * inv_u + centre;
            const float tx1 = xb[2 * p + 1] * inv_u + centre;
            const float w0  = cw ? cw[2 * p + 0] : 1.0f;
            const float w1  = cw ? cw[2 * p + 1] : 1.0f;
            if (tid < 64) {
                const float d0 = tx0 - (float) tid;
                const float d1 = tx1 - (float) tid;
                s_err0[tid] = w0 * d0 * d0 * ec_scale;
                s_err1[tid] = w1 * d1 * d1 * ec_scale;
            }
            __syncthreads();
            for (int i = tid; i < 4096; i += BLOCK_SZ) {
                s_e01_f[i] = s_err0[i & 63] + s_err1[i >> 6];
            }
            __syncthreads();

            const bool write_bt = (step >= bt_from_step);
            uint8_t * btr = bt + (size_t) ri * S;

            if constexpr (M_PER_LANE == 1) {
                // 2-base ILP per warp for AIT25V2 (N_BASE=1024 is always even & divisible by 2*G*N_WARPS).
                for (int b0 = (grp * N_WARPS + warp) * 2; b0 < N_BASE; b0 += G * N_WARPS * 2) {
                    const int b1 = b0 + 1;
                    float bestA = 1e30f, bestB = 1e30f;
                    int bhiA = 0, bhiB = 0;
                    const int nA = (b0 << K_BITS) | lane;
                    const int nB = (b1 << K_BITS) | lane;
                    uint32_t pA = (uint32_t) nA * K_MULT;
                    uint32_t pB = (uint32_t) nB * K_MULT;
                    if (step == 0) {
                        #pragma unroll 1
                        for (int hi = 0; hi < N_HI; ++hi) {
                            const int prevA = (hi << (O - K_BITS)) | b0;
                            const int prevB = (hi << (O - K_BITS)) | b1;
                            const float mA = (pre_state < 0 || prevA == pre_state) ? s_e01_f[aitv2_ih4_alt_idx64(pA)] : 60000.0f;
                            const float mB = (pre_state < 0 || prevB == pre_state) ? s_e01_f[aitv2_ih4_alt_idx64(pB)] : 60000.0f;
                            pA += P_STEP; pB += P_STEP;
                            if (mA < bestA) { bestA = mA; bhiA = hi; }
                            if (mB < bestB) { bestB = mB; bhiB = hi; }
                        }
                    } else {
                        const float pcAl = __half2float(cur[(lane << (O - K_BITS)) | b0]);
                        const float pcBl = __half2float(cur[(lane << (O - K_BITS)) | b1]);
                        #pragma unroll 4
                        for (int h = 0; h < 32; ++h) {
                            const float pcA = __shfl_sync(0xFFFFFFFFu, pcAl, h);
                            const float pcB = __shfl_sync(0xFFFFFFFFu, pcBl, h);
                            const float mA = pcA + s_e01_f[aitv2_ih4_alt_idx64(pA)];
                            const float mB = pcB + s_e01_f[aitv2_ih4_alt_idx64(pB)];
                            pA += P_STEP; pB += P_STEP;
                            if (mA < bestA) { bestA = mA; bhiA = h; }
                            if (mB < bestB) { bestB = mB; bhiB = h; }
                        }
                    }
                    nxt_buf[nA] = __float2half(fminf(bestA, 60000.0f));
                    nxt_buf[nB] = __float2half(fminf(bestB, 60000.0f));
                    if (write_bt) {
                        aitv2_st_cs_u8(&btr[nA], (uint8_t) bhiA);
                        aitv2_st_cs_u8(&btr[nB], (uint8_t) bhiB);
                    }
                }
            } else {
                for (int base = grp * N_WARPS + warp; base < N_BASE; base += G * N_WARPS) {
                    float best0 = 1e30f, best1 = 1e30f, best2 = 1e30f, best3 = 1e30f;
                    int bhi0 = 0, bhi1 = 0, bhi2 = 0, bhi3 = 0;
                    const int n0 = (base << K_BITS) | lane;
                    uint32_t prod0 = (uint32_t) n0 * K_MULT;
                    uint32_t prod1 = (uint32_t) (n0 + 32) * K_MULT;
                    uint32_t prod2 = (uint32_t) (n0 + 64) * K_MULT;
                    uint32_t prod3 = (uint32_t) (n0 + 96) * K_MULT;
                    if (step == 0) {
                        #pragma unroll 1
                        for (int hi = 0; hi < N_HI; ++hi) {
                            const int prev = (hi << (O - K_BITS)) | base;
                            const bool valid = (pre_state < 0 || prev == pre_state);
                            { const float m = valid ? s_e01_f[aitv2_ih4_alt_idx64(prod0)] : 60000.0f; prod0 += P_STEP; if (m < best0) { best0 = m; bhi0 = hi; } }
                            if constexpr (M_PER_LANE >= 2) { const float m = valid ? s_e01_f[aitv2_ih4_alt_idx64(prod1)] : 60000.0f; prod1 += P_STEP; if (m < best1) { best1 = m; bhi1 = hi; } }
                            if constexpr (M_PER_LANE >= 4) {
                                { const float m = valid ? s_e01_f[aitv2_ih4_alt_idx64(prod2)] : 60000.0f; prod2 += P_STEP; if (m < best2) { best2 = m; bhi2 = hi; } }
                                { const float m = valid ? s_e01_f[aitv2_ih4_alt_idx64(prod3)] : 60000.0f; prod3 += P_STEP; if (m < best3) { best3 = m; bhi3 = hi; } }
                            }
                        }
                    } else {
                        for (int hi0 = 0; hi0 < N_HI; hi0 += 32) {
                            const float pc_load = __half2float(cur[((hi0 + lane) << (O - K_BITS)) | base]);
                            #pragma unroll 4
                            for (int h = 0; h < 32; ++h) {
                                const int hi = hi0 + h;
                                const float pc = __shfl_sync(0xFFFFFFFFu, pc_load, h);
                                { const float m = pc + s_e01_f[aitv2_ih4_alt_idx64(prod0)]; prod0 += P_STEP; if (m < best0) { best0 = m; bhi0 = hi; } }
                                if constexpr (M_PER_LANE >= 2) { const float m = pc + s_e01_f[aitv2_ih4_alt_idx64(prod1)]; prod1 += P_STEP; if (m < best1) { best1 = m; bhi1 = hi; } }
                                if constexpr (M_PER_LANE >= 4) {
                                    { const float m = pc + s_e01_f[aitv2_ih4_alt_idx64(prod2)]; prod2 += P_STEP; if (m < best2) { best2 = m; bhi2 = hi; } }
                                    { const float m = pc + s_e01_f[aitv2_ih4_alt_idx64(prod3)]; prod3 += P_STEP; if (m < best3) { best3 = m; bhi3 = hi; } }
                                }
                            }
                        }
                    }
                    nxt_buf[n0] = __float2half(fminf(best0, 60000.0f));
                    if (write_bt) aitv2_st_cs_u8(&btr[n0], (uint8_t) bhi0);
                    if constexpr (M_PER_LANE >= 2) {
                        nxt_buf[n0 + 32] = __float2half(fminf(best1, 60000.0f));
                        if (write_bt) aitv2_st_cs_u8(&btr[n0 + 32], (uint8_t) bhi1);
                    }
                    if constexpr (M_PER_LANE >= 4) {
                        nxt_buf[n0 + 64] = __float2half(fminf(best2, 60000.0f));
                        nxt_buf[n0 + 96] = __float2half(fminf(best3, 60000.0f));
                        if (write_bt) {
                            aitv2_st_cs_u8(&btr[n0 + 64], (uint8_t) bhi2);
                            aitv2_st_cs_u8(&btr[n0 + 96], (uint8_t) bhi3);
                        }
                    }
                }
            }
            half * tmp = cur; cur = nxt_buf; nxt_buf = tmp;
            sync_job();
            if ((step & 63) == 63) {
                const int s_start = grp * (S / G), s_end = s_start + (S / G);
                uint32_t best = 0x7C00u;
                for (int s = s_start + tid; s < s_end; s += BLOCK_SZ) {
                    best = min(best, (uint32_t) __half_as_ushort(cur[s]));
                }
                best = __reduce_min_sync(0xFFFFFFFFu, best);
                if (lane == 0) s_wk[warp] = best;
                __syncthreads();
                if (tid < 32) {
                    uint32_t v = (tid < N_WARPS) ? s_wk[tid] : 0x7C00u;
                    v = __reduce_min_sync(0xFFFFFFFFu, v);
                    if (tid == 0) s_min_val_u = v;
                }
                __syncthreads();
                uint32_t gb = s_min_val_u;
                if constexpr (G > 1) {
                    if (tid == 0) g_shared_min[job * G + grp] = s_min_val_u;
                    sync_job();
                    gb = g_shared_min[job * G];
                    for (int g = 1; g < G; ++g) gb = min(gb, g_shared_min[job * G + g]);
                }
                const half mh = __ushort_as_half((uint16_t) gb);
                for (int s = s_start + tid; s < s_end; s += BLOCK_SZ) {
                    cur[s] = __hsub(cur[s], mh);
                }
                sync_job();
            }
        }
    };

    // Pass 1: symmetric P1_EFF steps before + P1_EFF steps after ri == 0.
    // Writes bt ONLY for the last P1_EFF steps (ri = 0 .. P1_EFF - 1), traces back to ri == 0.
    const int p1_roll = (STEPS - P1_EFF) & (STEPS - 1);
    run_fwd(p1_roll, P1_TOT, -1, P1_EFF);
    half * end_buf = ((P1_TOT & 1) == 0) ? s_h0 : s_h1;
    const int s_start = grp * (S / G), s_end = s_start + (S / G);
    uint32_t best = 0x7C00FFFFu;
    for (int s = s_start + tid; s < s_end; s += BLOCK_SZ) {
        const uint32_t key = ((uint32_t) __half_as_ushort(end_buf[s]) << 16) | (uint32_t) s;
        if (key < best) best = key;
    }
    best = __reduce_min_sync(0xFFFFFFFFu, best);
    if (lane == 0) s_wk[warp] = best;
    __syncthreads();
    if (tid < 32) {
        uint32_t v = (tid < N_WARPS) ? s_wk[tid] : 0x7C00FFFFu;
        v = __reduce_min_sync(0xFFFFFFFFu, v);
        if (tid == 0) s_min_key = v;
    }
    __syncthreads();
    int best_s = (int) (s_min_key & 0xFFFFu);
    if constexpr (G > 1) {
        if (tid == 0) g_shared_min[job * G + grp] = s_min_key;
        sync_job();
        if (grp == 0 && tid == 0) {
            uint32_t gb = g_shared_min[job * G];
            for (int g = 1; g < G; ++g) {
                const uint32_t v = g_shared_min[job * G + g];
                if (v < gb) gb = v;
            }
            g_anchor[job] = (int) (gb & 0xFFFFu);
        }
        sync_job();
        best_s = g_anchor[job];
    }
    if (grp == 0 && tid == 0) {
        int st = best_s;
        for (int step = P1_TOT - 1; step >= P1_EFF; --step) {
            const int ri = (step + p1_roll) & (STEPS - 1);
            st = ((int) bt[(size_t) ri * S + st] << (O - K_BITS)) | (st >> K_BITS);
        }
        if constexpr (G > 1) g_anchor[job] = st;
        else                 s_min_val_u = (uint32_t) st;
    }
    sync_job();
    const int anchor = (G > 1) ? g_anchor[job] : (int) s_min_val_u;

    // Pass 2: exact closed ring from anchor to anchor.
    run_fwd(0, STEPS, anchor, 0);
    if (grp == 0 && tid == 0) {
        int st = anchor;
        for (int step = STEPS - 1; step >= 0; --step) {
            s_syms[(STEPS - 1) - step] = (uint8_t) (st & (int) SYM_MASK);
            st = ((int) bt[(size_t) step * S + st] << (O - K_BITS)) | (st >> K_BITS);
        }
        static_assert(STEPS * K_BITS == ROW_WORDS * 32, "ring payload must fill exact ROW_WORDS");
        for (int wi = 0; wi < ROW_WORDS; ++wi) {
            const int bit_lo = wi * 32;
            const int p0 = bit_lo / K_BITS;
            const int p1 = (bit_lo + 31) / K_BITS;
            uint32_t word = 0u;
            #pragma unroll 1
            for (int p = p0; p <= p1; ++p) {
                const uint32_t sym = (uint32_t) s_syms[p];
                const int rel = p * K_BITS - bit_lo;
                if (rel >= 0) word |= sym << rel;
                else          word |= sym >> (-rel);
            }
            bw_soa[wi * 16 + r_loc] = word;
        }
    }
#else
    (void) x_rot; (void) col_w; (void) d_row; (void) w_out; (void) bt_buf; (void) g_cost;
    (void) g_bar_cnt; (void) g_bar_gen; (void) g_shared_min; (void) g_anchor;
    (void) M; (void) K; (void) row_off; (void) blk_start; (void) blk_count; (void) centre; (void) legacy_u2;
#endif
}

static int aitvl_v2_nclose(int ring_k, int steps) {
    const int v_per_step = ring_k / steps;
    const int min_nc = std::max(8, (16 + v_per_step - 1) / v_per_step);
    const int def_nc = std::min(std::max(min_nc, 24), steps - 1);
    const char * e = std::getenv("AMP_AITVL_V2_NCLOSE");
    if (e && e[0] != '\0') {
        const int v = std::atoi(e);
        if (v >= min_nc && v < steps) return v;
        fprintf(stderr, "[aitvl-cuda] WARNING: AMP_AITVL_V2_NCLOSE=%d out of range [%d, %d); using %d\n",
                v, min_nc, steps, def_nc);
    }
    // Default 24 (bounded below by max(8, ceil(16/V))) reduces opt-in beam total MSE delta from +3.54..+3.96%
    // (legacy 3-step steer) to +2.49..+2.65% on real 256x3072 R=512 rows, and brings c<16 within +-2% of interior.
    return def_nc;
}

template <int L_BITS, int K_BITS, uint32_t K_MULT, int STEPS, int BLOCK_SZ>
static __device__ __noinline__ const float * dev_aitv2_exact_tail_close(
        const float * __restrict__ xb,
        const float * __restrict__ cw,
        uint8_t     * __restrict__ j_bp_tail,
        float       * __restrict__ j_v0,
        float       * __restrict__ j_v1,
        float       * s_err0,
        float       * s_err1,
        float       * s_vn,
        float inv_u, float centre, float ec_scale, int anchor, int n_close) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int O = L_BITS - K_BITS;
    constexpr int S = 1 << O;
    constexpr int N_HI = 1 << K_BITS;
    constexpr int N_BASE = S >> K_BITS;
    constexpr int M_PER_LANE = N_HI >> 5;
    constexpr uint32_t K_SHIFT_BASE = (uint32_t) (O - K_BITS);
    constexpr int N_WARPS = BLOCK_SZ / 32;
    const int t_split = STEPS - n_close;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float * v_nxt = j_v0;
    float * v_cur = j_v1;
    for (int s = tid; s < S; s += BLOCK_SZ) v_nxt[s] = CUDART_INF_F;
    __syncthreads();
    if (tid == 0) v_nxt[anchor] = 0.0f;
    __syncthreads();

    float * warp_vn = s_vn + warp * N_HI;
    for (int step = STEPS - 1; step >= t_split; --step) {
        const int ci = step - t_split;
        const int p  = (STEPS - 1) - step;
        const float tx0 = xb[2 * p + 0] * inv_u + centre;
        const float tx1 = xb[2 * p + 1] * inv_u + centre;
        const float w0  = cw ? cw[2 * p + 0] : 1.0f;
        const float w1  = cw ? cw[2 * p + 1] : 1.0f;
        if (tid < 64) {
            const float d0 = tx0 - (float) tid;
            const float d1 = tx1 - (float) tid;
            s_err0[tid] = w0 * d0 * d0 * ec_scale;
            s_err1[tid] = w1 * d1 * d1 * ec_scale;
        }
        __syncthreads();

        uint8_t * bt_c = j_bp_tail + (size_t) ci * (size_t) S;
        for (int base = warp; base < N_BASE; base += N_WARPS) {
            const float * vn_src = v_nxt + ((size_t) base << K_BITS);
            bool lane_fin = false;
            #pragma unroll
            for (int m = 0; m < M_PER_LANE; ++m) {
                const int b = lane + m * 32;
                const float val = vn_src[b];
                warp_vn[b] = val;
                lane_fin = lane_fin || (val < CUDART_INF_F);
            }
            __syncwarp();
            const bool base_active = __any_sync(0xFFFFFFFFu, lane_fin);
            #pragma unroll
            for (int hm = 0; hm < M_PER_LANE; ++hm) {
                const uint32_t hi = (uint32_t) (lane + hm * 32);
                const uint32_t st = (hi << K_SHIFT_BASE) | (uint32_t) base;
                if (!base_active) {
                    v_cur[st] = CUDART_INF_F;
                    bt_c[st]  = 0u;
                } else {
                    const uint32_t st_sh = st << K_BITS;
                    float best_c = CUDART_INF_F;
                    uint32_t best_b = 0u;
                    for (uint32_t b = 0; b < (uint32_t) N_HI; ++b) {
                        const float vn = warp_vn[b];
                        if (vn < CUDART_INF_F) {
                            const uint32_t prod = (st_sh | b) * K_MULT;
                            const uint32_t s = (prod & 0x0F0F0F0Fu) + ((prod >> 4) & 0x0F0F0F0Fu);
                            const uint32_t q = s + (s >> 16);
                            const float c = vn + s_err0[q & 0x3Fu] + s_err1[(q >> 8) & 0x3Fu];
                            if (c < best_c) { best_c = c; best_b = b; }
                        }
                    }
                    v_cur[st] = best_c;
                    bt_c[st]  = (uint8_t) best_b;
                }
            }
            __syncwarp();
        }
        __syncthreads();
        float * tmp = v_cur; v_cur = v_nxt; v_nxt = tmp;
    }
    return v_nxt;
#else
    (void) xb; (void) cw; (void) j_bp_tail; (void) j_v0; (void) j_v1;
    (void) s_err0; (void) s_err1; (void) s_vn; (void) inv_u; (void) centre; (void) ec_scale; (void) anchor;
    (void) n_close;
    return nullptr;
#endif
}

// Fast pruned beam-search tail-biting Viterbi for v2 formats (AIT25V2 / AIT3V2 / AIT35V2):
//   - Keeps top-M_BEAM UNIQUE O-bit states per step via active-base grouping (zero duplicate states,
//     zero collisions, zero 128 KiB state array in SMEM/HBM).
//   - 100% deterministic ordering by state index (ascending base + ascending sym via warp ballot prefix
//     sum; parent ties broken by smallest parent state) -> byte-identical across repeated runs.
//   - Exact 2-pass adaptive 256-bin histogram threshold selection in shared memory (zero global
//     candidate buffer, zero sorting, FP32 DP costs — zero FP16 saturation/precision loss).
//   - Zero-IMAD exact IH4_ALT decoding using 512 B s_err0/s_err1 tables (no 16 KiB LUT build).
//   - Exact backward tail closure over all S states for the last n_close >= max(8, ceil(16 / V)) steps
//     (FP32 value-to-go V_t(s) with V_T(anchor) = 0, else +inf; unsteered forward beam stops at
//     t_split = STEPS - n_close; picks argmin_i [J_{t_split}(s_i) + V_{t_split}(s_i)] and follows stored
//     best branches to anchor). Legacy 3-step suffix steering kept only under AMP_AITVL_V2_LEGACY_STEER=1.
//   - Single-loop Pass 1 / Pass 2 + __noinline__ tail closure keeps 0 B spills on sm_80/86/89.
//   - Overrides: AMP_AITVL_V2_BEAM={0,256,512,1024} (0 = fast exact S=32768);
//                AMP_AITVL_V2_NCLOSE=<int> (>= max(8, ceil(16/V)), default 24);
//                AMP_AITVL_V2_EXACT=1 restores legacy exact k_aitv2_enc_tb_warp.
template <int RING_K, int L_BITS, int K_BITS, uint32_t K_MULT, int SCALE_META_BYTES, int P1_HALF, int M_BEAM, int BLOCK_SZ = 256>
__global__ void __launch_bounds__(BLOCK_SZ, 4) k_aitv2_enc_tb_beam(
        const float * __restrict__ x_rot,
        const float * __restrict__ col_w,
        const float * __restrict__ d_row,
        uint8_t     * __restrict__ w_out,
        uint16_t    * __restrict__ bp_par,
        uint8_t     * __restrict__ bp_sym,
        uint8_t     * __restrict__ bp_tail,
        float       * __restrict__ g_vbuf,
        int M, int K, int row_off, int blk_start, int blk_count, float centre, int legacy_u2 = 0, int n_close_arg = 0,
        int exp_rows = 0, int cw_stride = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int O = L_BITS - K_BITS;
    constexpr int S = 1 << O;
    constexpr int N_HI = 1 << K_BITS;
    constexpr int N_BASE = S >> K_BITS;
    constexpr int M_PER_LANE = N_HI >> 5;
    constexpr int STEPS = RING_K / 2;
    constexpr int V_PER_STEP = RING_K / STEPS;
    constexpr int MIN_CLOSE_RAW = (16 + V_PER_STEP - 1) / V_PER_STEP;
    constexpr int MIN_CLOSE = (MIN_CLOSE_RAW > 8) ? MIN_CLOSE_RAW : 8;
    constexpr int ROW_WORDS = (STEPS * K_BITS + 31) / 32;
    constexpr int BLK_B = 16 * ROW_WORDS * 4;
    constexpr uint32_t SYM_MASK = (uint32_t) (N_HI - 1);
    constexpr uint32_t BASE_MASK = (uint32_t) (N_BASE - 1);
    constexpr uint32_t K_SHIFT_BASE = (uint32_t) (O - K_BITS);
    constexpr int N_WARPS = BLOCK_SZ / 32;
    constexpr int P1_EFF = (P1_HALF * 2 > STEPS) ? (STEPS / 2) : P1_HALF;
    constexpr int P1_TOT = P1_EFF * 2;
    static_assert(M_BEAM == 256 || M_BEAM == 512 || M_BEAM == 1024, "M_BEAM must be 256, 512, or 1024");
    static_assert(P1_EFF >= 3 && P1_TOT <= STEPS, "P1_EFF out of range");
    static_assert(MIN_CLOSE >= 8 && MIN_CLOSE < STEPS, "MIN_CLOSE out of range");
    static_assert(3 * K_BITS >= O, "exact tail closure requires full reachability within MIN_CLOSE");

    const int n_blk = K / RING_K;
    const int job = blockIdx.x;
    const int row_loc = job / blk_count;
    const int blk = blk_start + (job - row_loc * blk_count);
    const int row = row_off + row_loc;
    if (row >= M || blk >= n_blk) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const float unit = d_row[row];
    const int slab = row >> 4, r_loc = row & 15;
    const size_t pay_b = (size_t) n_blk * (size_t) BLK_B;
    uint32_t * bw_soa = reinterpret_cast<uint32_t *>(w_out + (size_t) slab * (pay_b + (size_t) SCALE_META_BYTES) + (size_t) blk * BLK_B);
    if (unit <= 1e-12f) {
        if (tid < ROW_WORDS) bw_soa[tid * 16 + r_loc] = 0u;
        return;
    }

    const bool use_exact_tail = (n_close_arg > 0 && bp_tail != nullptr && g_vbuf != nullptr);
    const int n_close = use_exact_tail ? ((n_close_arg < MIN_CLOSE) ? MIN_CLOSE : ((n_close_arg >= STEPS) ? (STEPS - 1) : n_close_arg)) : 0;
    const int t_split = STEPS - n_close;

    uint16_t * j_bp_par = bp_par + (size_t) job * (size_t) STEPS * (size_t) M_BEAM;
    uint8_t  * j_bp_sym = bp_sym + (size_t) job * (size_t) STEPS * (size_t) M_BEAM;
    uint8_t  * j_bp_tail = use_exact_tail ? (bp_tail + (size_t) job * (size_t) n_close * (size_t) S) : nullptr;
    float    * j_v0      = use_exact_tail ? (g_vbuf  + (size_t) job * (size_t) 2 * (size_t) S) : nullptr;
    float    * j_v1      = use_exact_tail ? (j_v0 + S) : nullptr;
    const float * xb = x_rot + (size_t) row * (size_t) K + (size_t) blk * RING_K;
    const float * cw = col_w ? (col_w + aitvl_exp_off(row, exp_rows, cw_stride) + (size_t) blk * RING_K) : nullptr;
    const float inv_u = 1.0f / unit;
    const float ec_scale = legacy_u2 ? (unit * unit) : (col_w ? 0.0625f : 0.25f);

    __shared__ float    s_err0[64];
    __shared__ float    s_err1[64];
    __shared__ union {
        struct {
            uint16_t st_cur[M_BEAM];
            uint16_t st_nxt[M_BEAM];
            float    co_cur[M_BEAM];
            float    co_nxt[M_BEAM];
            int16_t  par_next[M_BEAM];
            uint16_t act_base[M_BEAM];
        } fwd;
        float vn[N_WARPS][N_HI];
    } s_u;
    __shared__ int      s_base_head[N_BASE];
    __shared__ uint32_t s_hist[256];
    __shared__ float    s_wmin[N_WARPS];
    __shared__ float    s_wmax[N_WARPS];
    __shared__ uint8_t  s_syms[STEPS];
    __shared__ int      s_n_act;
    __shared__ int      s_out;
    __shared__ int      s_bcut;
    __shared__ float    s_cmin;
    __shared__ float    s_cmax;
    __shared__ float    s_lo;
    __shared__ float    s_hi;
    __shared__ float    s_cut_lo;
    __shared__ float    s_cut_hi;
    __shared__ uint32_t s_next_min_u;
    __shared__ int      s_anchor;
    __shared__ int      s_cur_len;
    __shared__ float    s_prev_span;

    uint16_t * s_st_cur   = s_u.fwd.st_cur;
    uint16_t * s_st_nxt   = s_u.fwd.st_nxt;
    float    * s_co_cur   = s_u.fwd.co_cur;
    float    * s_co_nxt   = s_u.fwd.co_nxt;
    int16_t  * s_par_next = s_u.fwd.par_next;
    uint16_t * s_act_base = s_u.fwd.act_base;

    auto ih4_ec = [&](uint32_t prod) -> float {
        const uint32_t s = (prod & 0x0F0F0F0Fu) + ((prod >> 4) & 0x0F0F0F0Fu);
        const uint32_t q = s + (s >> 16);
        return s_err0[q & 0x3Fu] + s_err1[(q >> 8) & 0x3Fu];
    };

    auto eval_base_lane = [&](uint32_t base, uint32_t sym, float & best_c, int & best_p) {
        best_c = 1e30f;
        best_p = 0;
        uint32_t best_st = 0xFFFFFFFFu;
        const uint32_t base_sh = base << K_BITS;
        int pi = s_base_head[base];
        while (pi != -1) {
            const uint32_t st_p = (uint32_t) s_st_cur[pi];
            const uint32_t hi = st_p >> K_SHIFT_BASE;
            const float pc = s_co_cur[pi];
            const uint32_t full = (hi << O) | base_sh | sym;
            const float c = pc + ih4_ec(full * K_MULT);
            if (c < best_c || (c == best_c && st_p < best_st)) {
                best_c = c;
                best_p = pi;
                best_st = st_p;
            }
            pi = (int) s_par_next[pi];
        }
    };

    const float * v_final = nullptr;
    constexpr int p1_roll = (STEPS - P1_EFF) & (STEPS - 1);

    // Single loop emits ONE copy of the forward beam (saves registers & prevents R=256 spills).
    for (int pass = 0; pass < 2; ++pass) {
        const int roll         = (pass == 0) ? p1_roll : 0;
        const int n_steps      = (pass == 0) ? P1_TOT  : (use_exact_tail ? t_split : STEPS);
        const int bt_from_step = (pass == 0) ? (P1_EFF - 3) : 0;
        const bool steer_tail  = (pass == 1) && !use_exact_tail;
        const int pre_state    = (pass == 0) ? -1 : s_anchor;

        if (pre_state < 0) {
            constexpr int INIT_STEP = (S / M_BEAM) + 1;
            for (int i = tid; i < M_BEAM; i += BLOCK_SZ) {
                s_st_cur[i] = (uint16_t) ((i * INIT_STEP) & (S - 1));
                s_co_cur[i] = 0.0f;
            }
            if (tid == 0) {
                s_cur_len = M_BEAM;
                s_prev_span = 1.0f;
            }
        } else {
            if (tid == 0) {
                s_st_cur[0] = (uint16_t) pre_state;
                s_co_cur[0] = 0.0f;
                s_cur_len = 1;
                s_prev_span = 1.0f;
            }
        }
        __syncthreads();

        for (int step = 0; step < n_steps; ++step) {
            const int ri = (step + roll) & (STEPS - 1);
            const int p  = (STEPS - 1) - ri;
            const float tx0 = xb[2 * p + 0] * inv_u + centre;
            const float tx1 = xb[2 * p + 1] * inv_u + centre;
            const float w0  = cw ? cw[2 * p + 0] : 1.0f;
            const float w1  = cw ? cw[2 * p + 1] : 1.0f;
            if (tid < 64) {
                const float d0 = tx0 - (float) tid;
                const float d1 = tx1 - (float) tid;
                s_err0[tid] = w0 * d0 * d0 * ec_scale;
                s_err1[tid] = w1 * d1 * d1 * ec_scale;
            }
            for (int i = tid; i < N_BASE; i += BLOCK_SZ) s_base_head[i] = -1;
            if (tid == 0) s_n_act = 0;
            __syncthreads();

            const int cur_len = s_cur_len;
            for (int pi = tid; pi < cur_len; pi += BLOCK_SZ) {
                const uint32_t base = (uint32_t) s_st_cur[pi] & BASE_MASK;
                s_par_next[pi] = (int16_t) atomicExch(&s_base_head[base], pi);
            }
            __syncthreads();

            // Deterministic ascending-base compaction (zero atomicAdd arrival order).
            for (int b0 = 0; b0 < N_BASE; b0 += BLOCK_SZ) {
                const int base = b0 + tid;
                const bool act = (base < N_BASE) && (s_base_head[base] != -1);
                const uint32_t mask = __ballot_sync(0xFFFFFFFFu, act);
                const int base_off = s_n_act;
                if (lane == 0) s_hist[warp] = (uint32_t) __popc(mask);
                __syncthreads();
                int woff = base_off;
                #pragma unroll
                for (int w = 0; w < N_WARPS; ++w) if (w < warp) woff += (int) s_hist[w];
                if (act) s_act_base[woff + __popc(mask & ((1u << lane) - 1u))] = (uint16_t) base;
                if (tid == 0) {
                    int tot = 0;
                    #pragma unroll
                    for (int w = 0; w < N_WARPS; ++w) tot += (int) s_hist[w];
                    s_n_act = base_off + tot;
                }
                __syncthreads();
            }

            const int rem = n_steps - step;
            uint32_t sym_req_mask = 0u, sym_req_val = 0u;
            int syms_per_base = N_HI;
            if (steer_tail && rem <= 3) {
                if (rem == 1) {
                    sym_req_mask = SYM_MASK;
                    sym_req_val  = (uint32_t) pre_state & SYM_MASK;
                    syms_per_base = 1;
                } else if (rem == 2) {
                    sym_req_mask = SYM_MASK;
                    sym_req_val  = ((uint32_t) pre_state >> K_BITS) & SYM_MASK;
                    syms_per_base = 1;
                } else {
                    constexpr int REM3_BITS = O - 2 * K_BITS;
                    sym_req_mask = (1u << REM3_BITS) - 1u;
                    sym_req_val  = (uint32_t) pre_state >> (2 * K_BITS);
                    syms_per_base = N_HI >> REM3_BITS;
                }
            }

            const int n_act = s_n_act;
            const bool write_bt = (step >= bt_from_step);
            uint16_t * bpp = j_bp_par + (size_t) ri * (size_t) M_BEAM;
            uint8_t  * bps = j_bp_sym + (size_t) ri * (size_t) M_BEAM;
            const int n_cand_upper = n_act * syms_per_base;

            auto emit_det = [&](int em_mode, float cut_lo_v, float cut_hi_v) {
                for (int ab0 = 0; ab0 < n_act && s_out < M_BEAM; ab0 += N_WARPS) {
                    const int ab = ab0 + warp;
                    const bool has_base = (ab < n_act);
                    const uint32_t base = has_base ? (uint32_t) s_act_base[ab] : 0u;
                    const uint32_t nxt_hi = base << K_BITS;
                    #pragma unroll
                    for (int m = 0; m < M_PER_LANE; ++m) {
                        const uint32_t sym = (uint32_t) (lane + m * 32);
                        bool pred = false;
                        float bc = 0.0f;
                        int bp = 0;
                        if (has_base && ((sym & sym_req_mask) == sym_req_val)) {
                            eval_base_lane(base, sym, bc, bp);
                            if (em_mode == 0)      pred = true;
                            else if (em_mode == 1) pred = (bc < cut_lo_v);
                            else                   pred = (bc >= cut_lo_v && bc <= cut_hi_v);
                        }
                        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, pred);
                        const int cur_out = s_out;
                        if (lane == 0) s_hist[warp] = (uint32_t) __popc(mask);
                        __syncthreads();
                        int woff = cur_out;
                        #pragma unroll
                        for (int w = 0; w < N_WARPS; ++w) if (w < warp) woff += (int) s_hist[w];
                        if (pred) {
                            const int pos = woff + __popc(mask & ((1u << lane) - 1u));
                            if (pos < M_BEAM) {
                                s_st_nxt[pos] = (uint16_t) (nxt_hi | sym);
                                s_co_nxt[pos] = bc;
                                if (write_bt) {
                                    bpp[pos] = (uint16_t) bp;
                                    bps[pos] = (uint8_t) sym;
                                }
                                atomicMin(&s_next_min_u, __float_as_uint(bc));
                            }
                        }
                        if (tid == 0) {
                            int tot = 0;
                            #pragma unroll
                            for (int w = 0; w < N_WARPS; ++w) tot += (int) s_hist[w];
                            s_out = min(cur_out + tot, M_BEAM);
                        }
                        __syncthreads();
                        if (s_out >= M_BEAM) break;
                    }
                }
            };

            if (n_cand_upper <= M_BEAM) {
                if (tid == 0) {
                    s_out = 0;
                    s_next_min_u = 0x7F7FFFFFu;
                }
                __syncthreads();
                emit_det(0, 0.0f, 0.0f);
            } else {
                if (tid == 0) {
                    s_lo = 0.0f;
                    s_hi = fmaxf(s_prev_span * 1.5f, 1e-4f);
                    s_bcut = 255;
                }
                __syncthreads();

                for (int retry = 0; retry < 4; ++retry) {
                    s_hist[tid] = 0u;
                    __syncthreads();
                    const float lo = s_lo;
                    const float hi = s_hi;
                    const float inv_w = 254.0f / fmaxf(hi - lo, 1e-12f);
                    float lmin = 1e30f, lmax = 0.0f;

                    for (int ab = warp; ab < n_act; ab += N_WARPS) {
                        const uint32_t base = (uint32_t) s_act_base[ab];
                        #pragma unroll
                        for (int m = 0; m < M_PER_LANE; ++m) {
                            const uint32_t sym = (uint32_t) (lane + m * 32);
                            if ((sym & sym_req_mask) == sym_req_val) {
                                float bc; int bp;
                                eval_base_lane(base, sym, bc, bp);
                                lmin = fminf(lmin, bc);
                                lmax = fmaxf(lmax, bc);
                                int bin = (int) ((bc - lo) * inv_w);
                                if (bin < 0) bin = 0;
                                else if (bin > 255) bin = 255;
                                atomicAdd(&s_hist[bin], 1u);
                            }
                        }
                    }
                    #pragma unroll
                    for (int d = 16; d > 0; d >>= 1) {
                        lmin = fminf(lmin, __shfl_xor_sync(0xFFFFFFFFu, lmin, d));
                        lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, d));
                    }
                    if (lane == 0) { s_wmin[warp] = lmin; s_wmax[warp] = lmax; }
                    __syncthreads();
                    if (tid == 0) {
                        float mn = s_wmin[0], mx = s_wmax[0];
                        #pragma unroll
                        for (int w = 1; w < N_WARPS; ++w) {
                            mn = fminf(mn, s_wmin[w]);
                            mx = fmaxf(mx, s_wmax[w]);
                        }
                        s_cmin = mn;
                        s_cmax = mx;
                        uint32_t acc = 0u;
                        int bcut = 255;
                        for (int b = 0; b < 256; ++b) {
                            acc += s_hist[b];
                            if (acc >= (uint32_t) M_BEAM) { bcut = b; break; }
                        }
                        s_bcut = bcut;
                        const float bw = fmaxf(hi - lo, 1e-12f) / 254.0f;
                        const float cut_lo = lo + (float) bcut * bw;
                        const float cut_hi = (bcut == 255) ? mx : (lo + (float) (bcut + 1) * bw);
                        s_cut_lo = cut_lo;
                        s_cut_hi = cut_hi;
                        if (bcut < 255 && (bcut >= 4 || retry == 3)) {
                            s_prev_span = fmaxf((cut_hi - mn) * 1.35f, 1e-4f);
                        } else if (bcut == 255) {
                            s_lo = mn;
                            s_hi = fmaxf(mx, mn + 1e-4f);
                        } else {
                            s_lo = mn;
                            s_hi = fmaxf(cut_hi, mn + 1e-6f);
                        }
                    }
                    __syncthreads();
                    if (s_bcut < 255 && s_bcut >= 4) break;
                }

                if (tid == 0) {
                    s_out = 0;
                    s_next_min_u = __float_as_uint(s_cmin);
                }
                __syncthreads();
                const float cut_lo = s_cut_lo;
                const float cut_hi = s_cut_hi;
                emit_det(1, cut_lo, cut_hi);
                if (s_out < M_BEAM) emit_det(2, cut_lo, cut_hi);
            }

            const int nxt_len = min(s_out, M_BEAM);
            const float nmin = __uint_as_float(s_next_min_u);
            for (int i = tid; i < nxt_len; i += BLOCK_SZ) {
                s_st_cur[i] = s_st_nxt[i];
                s_co_cur[i] = fmaxf(s_co_nxt[i] - nmin, 0.0f);
            }
            if (tid == 0) s_cur_len = nxt_len;
            __syncthreads();
        }

        if (pass == 0) {
            if (tid == 0) {
                int best = 0;
                float bc = s_co_cur[0];
                uint32_t best_st = (uint32_t) s_st_cur[0];
                for (int i = 1; i < s_cur_len; ++i) {
                    const float c = s_co_cur[i];
                    const uint32_t st_i = (uint32_t) s_st_cur[i];
                    if (c < bc || (c == bc && st_i < best_st)) { bc = c; best = i; best_st = st_i; }
                }
                int slot = best;
                for (int step = P1_TOT - 1; step >= P1_EFF; --step) {
                    const int ri = (step + p1_roll) & (STEPS - 1);
                    slot = (int) j_bp_par[(size_t) ri * (size_t) M_BEAM + (size_t) slot];
                }
                const uint32_t s_m1 = (uint32_t) j_bp_sym[(size_t) (STEPS - 1) * (size_t) M_BEAM + (size_t) slot];
                slot = (int) j_bp_par[(size_t) (STEPS - 1) * (size_t) M_BEAM + (size_t) slot];
                const uint32_t s_m2 = (uint32_t) j_bp_sym[(size_t) (STEPS - 2) * (size_t) M_BEAM + (size_t) slot];
                slot = (int) j_bp_par[(size_t) (STEPS - 2) * (size_t) M_BEAM + (size_t) slot];
                const uint32_t s_m3 = (uint32_t) j_bp_sym[(size_t) (STEPS - 3) * (size_t) M_BEAM + (size_t) slot];
                s_anchor = (int) (((s_m3 << (2 * K_BITS)) | (s_m2 << K_BITS) | s_m1) & (uint32_t) (S - 1));
            }
            __syncthreads();
            if (use_exact_tail) {
                v_final = dev_aitv2_exact_tail_close<L_BITS, K_BITS, K_MULT, STEPS, BLOCK_SZ>(
                        xb, cw, j_bp_tail, j_v0, j_v1, s_err0, s_err1, &s_u.vn[0][0],
                        inv_u, centre, ec_scale, s_anchor, n_close);
            }
        }
    }

    if (tid == 0) {
        if (use_exact_tail) {
            int slot = 0;
            uint32_t best_st = (uint32_t) s_st_cur[0];
            float best_tot = s_co_cur[0] + v_final[best_st];
            for (int i = 1; i < s_cur_len; ++i) {
                const uint32_t st_i = (uint32_t) s_st_cur[i];
                const float tot = s_co_cur[i] + v_final[st_i];
                if (tot < best_tot || (tot == best_tot && st_i < best_st)) {
                    best_tot = tot; slot = i; best_st = st_i;
                }
            }
            uint32_t cur_s = best_st;
            for (int step = t_split; step < STEPS; ++step) {
                const uint8_t b = j_bp_tail[(size_t) (step - t_split) * (size_t) S + (size_t) cur_s];
                s_syms[(STEPS - 1) - step] = b;
                cur_s = ((cur_s & BASE_MASK) << K_BITS) | (uint32_t) b;
            }
            for (int step = t_split - 1; step >= 0; --step) {
                s_syms[(STEPS - 1) - step] = j_bp_sym[(size_t) step * (size_t) M_BEAM + (size_t) slot];
                slot = (int) j_bp_par[(size_t) step * (size_t) M_BEAM + (size_t) slot];
            }
        } else {
            int slot = 0;
            uint32_t best_st = (uint32_t) s_st_cur[0];
            float bc = s_co_cur[0];
            for (int i = 1; i < s_cur_len; ++i) {
                const uint32_t st_i = (uint32_t) s_st_cur[i];
                const float c = s_co_cur[i];
                if (c < bc || (c == bc && st_i < best_st)) { bc = c; slot = i; best_st = st_i; }
            }
            for (int step = STEPS - 1; step >= 0; --step) {
                s_syms[(STEPS - 1) - step] = j_bp_sym[(size_t) step * (size_t) M_BEAM + (size_t) slot];
                slot = (int) j_bp_par[(size_t) step * (size_t) M_BEAM + (size_t) slot];
            }
        }
        static_assert(STEPS * K_BITS == ROW_WORDS * 32, "ring payload must fill exact ROW_WORDS");
        for (int wi = 0; wi < ROW_WORDS; ++wi) {
            const int bit_lo = wi * 32;
            const int p0 = bit_lo / K_BITS;
            const int p1 = (bit_lo + 31) / K_BITS;
            uint32_t word = 0u;
            #pragma unroll 1
            for (int p = p0; p <= p1; ++p) {
                const uint32_t sym = (uint32_t) s_syms[p];
                const int rel = p * K_BITS - bit_lo;
                if (rel >= 0) word |= sym << rel;
                else          word |= sym >> (-rel);
            }
            bw_soa[wi * 16 + r_loc] = word;
        }
    }
#else
    (void) x_rot; (void) col_w; (void) d_row; (void) w_out; (void) bp_par; (void) bp_sym;
    (void) bp_tail; (void) g_vbuf;
    (void) M; (void) K; (void) row_off; (void) blk_start; (void) blk_count; (void) centre; (void) legacy_u2;
    (void) n_close_arg;
#endif
}

template <int NR_FIXED>
static __global__ void __launch_bounds__(256) k_aitvl_row_feedback_t(
        float * __restrict__ X,
        const float * __restrict__ U,
        const float * __restrict__ E,
        int64_t M, int64_t K, int64_t nr, int64_t remaining) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= K) return;
    if constexpr (NR_FIXED > 0) {
        float e[NR_FIXED];
        #pragma unroll
        for (int i = 0; i < NR_FIXED; ++i) {
            e[i] = E[(size_t) i * (size_t) K + (size_t) c];
        }
        for (int64_t r = blockIdx.y; r < remaining; r += gridDim.y) {
            float x = X[(size_t) r * (size_t) K + (size_t) c];
            #pragma unroll
            for (int i = 0; i < NR_FIXED; ++i) {
                x = fmaf(U[(size_t) i * (size_t) M + (size_t) r], e[i], x);
            }
            X[(size_t) r * (size_t) K + (size_t) c] = x;
        }
    } else {
        for (int64_t r = blockIdx.y; r < remaining; r += gridDim.y) {
            float x = X[(size_t) r * (size_t) K + (size_t) c];
            for (int64_t i = 0; i < nr; ++i) {
                x = fmaf(U[(size_t) i * (size_t) M + (size_t) r], E[(size_t) i * (size_t) K + (size_t) c], x);
            }
            X[(size_t) r * (size_t) K + (size_t) c] = x;
        }
    }
}

static __global__ void k_aitvl_row_feedback(float * X, const float * U, const float * E, int64_t M, int64_t K, int64_t nr, int64_t remaining) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= K) return;
    for (int64_t r = blockIdx.y; r < remaining; r += gridDim.y) {
        float x = X[r * K + c];
        for (int64_t i = 0; i < nr; ++i) x = fmaf(U[i * M + r], E[i * K + c], x);
        X[r * K + c] = x;
    }
}

// =================================================================================================
// Exact Input-Side Hessian LDLQ Feedback + Monotonic H_b Trellis Refinement + H_b Scale Refit
//   - k_aitvl_col_feedback: Y_b[r, c] = W_rot_b[r, c] + sum_{k < k_prev} E[r, k] * U_rot[k, k_prev + c]
//   - k_aitvl_h_refine_*:   exact monotonic ΔJ = 2 dq^T g + dq^T H_ww dq coordinate descent
//   - k_aitvl_h_scale_acc:  exact (u_b^T H_b y_b, u_b^T H_b u_b) accumulation for optimal scale refit
// =================================================================================================

static __global__ void __launch_bounds__(256) k_aitvl_col_feedback(
        const float * __restrict__ W_rot,   // [M, K]
        const float * __restrict__ E_all,   // [M, K]
        const float * __restrict__ U_rot,   // [K, K] row-major
        float       * __restrict__ Y_blk,   // [M, B]
        int M, int K, int k_prev, int B) {
    __shared__ float sE[16][32];
    __shared__ float sU[32][16];
    const int r_loc = threadIdx.y;
    const int c_loc = threadIdx.x;
    const int row   = blockIdx.y * 16 + r_loc;
    const int col   = blockIdx.x * 16 + c_loc;
    float acc = (row < M && col < B) ? W_rot[(size_t) row * K + k_prev + col] : 0.0f;
    const int tid = r_loc * 16 + c_loc;
    for (int k0 = 0; k0 < k_prev; k0 += 32) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256;
            const int er = idx >> 5, ek = idx & 31;
            const int gr = blockIdx.y * 16 + er;
            sE[er][ek] = (gr < M && k0 + ek < k_prev) ? E_all[(size_t) gr * K + k0 + ek] : 0.0f;
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256;
            const int uk = idx >> 4, uc = idx & 15;
            const int gc = blockIdx.x * 16 + uc;
            sU[uk][uc] = (k0 + uk < k_prev && gc < B) ? U_rot[(size_t) (k0 + uk) * K + k_prev + gc] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 32; ++k) acc = fmaf(sE[r_loc][k], sU[k][c_loc], acc);
        __syncthreads();
    }
    if (row < M && col < B) Y_blk[(size_t) row * B + col] = acc;
}

// Deterministic batched column feedback (fixed k = 0..k_prev-1 tile order, grid.z = expert).
static __global__ void __launch_bounds__(256) k_aitvl_col_feedback_batch(
        const float * __restrict__ W_rot,   // [B * exp_rows, K]
        const float * __restrict__ E_all,   // [B * exp_rows, K]
        const float * __restrict__ U_rot,   // [K, K] or [B, K, K]
        float       * __restrict__ Y_blk,   // [B * exp_rows, B_blk]
        int M, int K, int k_prev, int B_blk,
        int exp_rows, size_t u_stride) {
    __shared__ float sE[16][32];
    __shared__ float sU[32][16];
    const int e_idx  = (exp_rows > 0) ? (int) blockIdx.z : 0;
    const int r_base = (exp_rows > 0) ? (e_idx * exp_rows) : 0;
    const int r_cnt  = (exp_rows > 0) ? exp_rows : M;
    const float * U_e = (exp_rows > 0 && u_stride > 0) ? (U_rot + (size_t) e_idx * u_stride) : U_rot;
    const int r_loc = threadIdx.y;
    const int c_loc = threadIdx.x;
    const int row_l = blockIdx.y * 16 + r_loc;
    const int col   = blockIdx.x * 16 + c_loc;
    const int row_g = r_base + row_l;
    float acc = (row_l < r_cnt && col < B_blk) ? W_rot[(size_t) row_g * K + k_prev + col] : 0.0f;
    const int tid = r_loc * 16 + c_loc;
    for (int k0 = 0; k0 < k_prev; k0 += 32) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256;
            const int er = idx >> 5, ek = idx & 31;
            const int gr_l = blockIdx.y * 16 + er;
            sE[er][ek] = (gr_l < r_cnt && k0 + ek < k_prev) ? E_all[(size_t) (r_base + gr_l) * K + k0 + ek] : 0.0f;
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256;
            const int uk = idx >> 4, uc = idx & 15;
            const int gc = blockIdx.x * 16 + uc;
            sU[uk][uc] = (k0 + uk < k_prev && gc < B_blk) ? U_e[(size_t) (k0 + uk) * K + k_prev + gc] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 32; ++k) acc = fmaf(sE[r_loc][k], sU[k][c_loc], acc);
        __syncthreads();
    }
    if (row_l < r_cnt && col < B_blk) Y_blk[(size_t) row_g * B_blk + col] = acc;
}

// Deterministic batched row feedback (exact same i = 0..nr-1 fmaf order as k_aitvl_row_feedback_t).
template <int NR_FIXED>
static __global__ void __launch_bounds__(256) k_aitvl_row_feedback_batch_t(
        float * __restrict__ X,
        const float * __restrict__ U,
        const float * __restrict__ E,
        int64_t M, int64_t K, int64_t nr, int64_t remaining,
        size_t x_e_stride, size_t u_e_stride, size_t e_e_stride) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= K) return;
    const size_t e_idx = (size_t) blockIdx.z;
    float * Xe = X + e_idx * x_e_stride;
    const float * Ue = U + e_idx * u_e_stride;
    const float * Ee = E + e_idx * e_e_stride;
    if constexpr (NR_FIXED > 0) {
        float e[NR_FIXED];
        #pragma unroll
        for (int i = 0; i < NR_FIXED; ++i) {
            e[i] = Ee[(size_t) i * (size_t) K + (size_t) c];
        }
        for (int64_t r = blockIdx.y; r < remaining; r += gridDim.y) {
            float x = Xe[(size_t) r * (size_t) K + (size_t) c];
            #pragma unroll
            for (int i = 0; i < NR_FIXED; ++i) {
                x = fmaf(Ue[(size_t) i * (size_t) M + (size_t) r], e[i], x);
            }
            Xe[(size_t) r * (size_t) K + (size_t) c] = x;
        }
    } else {
        for (int64_t r = blockIdx.y; r < remaining; r += gridDim.y) {
            float x = Xe[(size_t) r * (size_t) K + (size_t) c];
            for (int64_t i = 0; i < nr; ++i) {
                x = fmaf(Ue[(size_t) i * (size_t) M + (size_t) r], Ee[(size_t) i * (size_t) K + (size_t) c], x);
            }
            Xe[(size_t) r * (size_t) K + (size_t) c] = x;
        }
    }
}

static __global__ void __launch_bounds__(256) k_aitvl_inv_scale_cols_batch(
        float * __restrict__ W,
        const float * __restrict__ pis,
        int64_t M, int64_t K, size_t w_e_stride, size_t pis_e_stride) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= K) return;
    const size_t e_idx = (size_t) blockIdx.z;
    const float p = pis[e_idx * pis_e_stride + (size_t) c];
    const float inv = (p != 0.0f) ? __fdiv_rn(1.0f, p) : 1.0f;
    float * We = W + e_idx * w_e_stride;
    for (int64_t r = blockIdx.y; r < M; r += gridDim.y) {
        We[(size_t) r * (size_t) K + (size_t) c] *= inv;
    }
}

static __global__ void __launch_bounds__(256) k_aitvl_gather_rows(
        const float * __restrict__ src_all,
        float * __restrict__ dst_blk,
        int B, int64_t M, int64_t K, int64_t r0, int64_t nr) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t row_elems = (size_t) nr * (size_t) K;
    const size_t tot = (size_t) B * row_elems;
    if (idx >= tot) return;
    const size_t e = idx / row_elems;
    const size_t rem = idx - e * row_elems;
    dst_blk[idx] = src_all[e * (size_t) M * (size_t) K + (size_t) r0 * (size_t) K + rem];
}

static __global__ void __launch_bounds__(256) k_aitvl_sub_err_batch(
        const float * __restrict__ W_s_all,
        const float * __restrict__ Q_blk,
        float * __restrict__ E_blk,
        int B, int64_t M, int64_t K, int64_t r0, int64_t nr) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t row_elems = (size_t) nr * (size_t) K;
    const size_t tot = (size_t) B * row_elems;
    if (idx >= tot) return;
    const size_t e = idx / row_elems;
    const size_t rem = idx - e * row_elems;
    E_blk[idx] = W_s_all[e * (size_t) M * (size_t) K + (size_t) r0 * (size_t) K + rem] - Q_blk[idx];
}

static __global__ void __launch_bounds__(256) k_aitvl_scatter_slabs(
        const uint8_t * __restrict__ src_blk,
        uint8_t * __restrict__ dst_all,
        int B, size_t round_bytes, size_t mat_bytes, size_t r0_byte_off) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t tot = (size_t) B * round_bytes;
    if (idx >= tot) return;
    const size_t e = idx / round_bytes;
    const size_t rem = idx - e * round_bytes;
    dst_all[e * mat_bytes + r0_byte_off + rem] = src_blk[idx];
}

// Compute g = H_b * (d * u - y) and update g after sparse changes via parallel thread block.
static __device__ __forceinline__ void h_recompute_g(
        const float * H, const float * u, const float * y, float d, float * g, int B, int tid) {
    for (int c = tid; c < B; c += 256) {
        const float * Hc = H + (size_t) c * B;
        float s = 0.0f;
        for (int j = 0; j < B; ++j) s = fmaf(Hc[j], fmaf(d, u[j], -y[j]), s);
        g[c] = s;
    }
    __syncthreads();
}

// Exact greedy 1-bit fine-flip coordinate descent for formats with independent per-weight ±DELTA fine bits
// (AIT1.75V and AIT3V). Guarantees strictly monotonic decrease in (d*u - y)^T H_b (d*u - y).
template <int B_MAX>
static __device__ __forceinline__ void h_refine_fine_bits(
        const float * H, const float * y, float d, float delta,
        float * u, uint8_t * fbits, float * g,
        float * s_best_v, int * s_best_i, int B, int max_flips, int tid,
        int * s_chosen_c, float * s_chosen_dq) {
    const float step_q = d * delta;
    const float step_q2 = step_q * step_q;
    for (int fl = 0; fl < max_flips; ++fl) {
        float lv = 0.0f; int li = -1;
        for (int c = tid; c < B; c += 256) {
            const float dir = fbits[c] ? -1.0f : 1.0f;
            const float dq  = dir * step_q;
            const float dJ  = fmaf(2.0f * dq, g[c], step_q2 * H[(size_t) c * B + c]);
            if (dJ < lv) { lv = dJ; li = c; }
        }
        const int warp = tid >> 5, lane = tid & 31;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, lv, off);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, li, off);
            if (ov < lv) { lv = ov; li = oi; }
        }
        if (lane == 0) { s_best_v[warp] = lv; s_best_i[warp] = li; }
        __syncthreads();
        if (tid == 0) {
            float bv = 0.0f; int bi = -1;
            for (int w = 0; w < 8; ++w) {
                if (s_best_v[w] < bv) { bv = s_best_v[w]; bi = s_best_i[w]; }
            }
            if (bi >= 0 && bv < -1e-11f) {
                const float dir = fbits[bi] ? -1.0f : 1.0f;
                fbits[bi] ^= 1u;
                u[bi] += dir * delta;
                *s_chosen_c  = bi;
                *s_chosen_dq = dir * step_q;
            } else {
                *s_chosen_c  = -1;
                *s_chosen_dq = 0.0f;
            }
        }
        __syncthreads();
        const int cc = *s_chosen_c;
        if (cc < 0) break;
        const float cdq = *s_chosen_dq;
        const float * Hcc = H + (size_t) cc * B;
        for (int j = tid; j < B; j += 256) g[j] = fmaf(cdq, Hcc[j], g[j]);
        __syncthreads();
    }
    (void) B_MAX;
}

static __device__ __forceinline__ uint32_t dev_ait175_q4(uint32_t st) {
    const uint32_t a = (st & AIT175V_MASK) * AIT175V_K0;
    return (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (__umulhi(a, AIT175V_K1) & 0x0F0F0F0Fu);
}

static __device__ __forceinline__ uint32_t dev_ait25_pair_q(uint32_t st_masked) {
    const uint32_t p = (st_masked & AIT25V_MASK) * AIT25V_K_MULT;
    return p - 15u * ((p >> 4) & 0x0F0F0F0Fu);
}

static __device__ __forceinline__ void dev_ait35_pair_q(uint32_t s, int ph, int & q0, int & q1) {
    const uint32_t ka = (ph==0)?AIT35V_KA_0:(ph==1)?AIT35V_KA_1:(ph==2)?AIT35V_KA_2:AIT35V_KA_3;
    const uint32_t kb = (ph==0)?AIT35V_KB_0:(ph==1)?AIT35V_KB_1:(ph==2)?AIT35V_KB_2:AIT35V_KB_3;
    const uint32_t a = s * ka, b = s * kb;
    const uint32_t q = (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (b - 15u * ((b >> 4) & 0x0F0F0F0Fu));
    q0 = (int) ((q >> 16) & 0xFFu);
    q1 = (int) ((q >> 24) & 0xFFu);
}

// Helper: block-wide argmin over 256 threads (returns winner in s_chosen_i / s_chosen_v).
static __device__ __forceinline__ void block_argmin_256(
        float lv, int li, float * s_wv, int * s_wi, float * s_out_v, int * s_out_i, int tid) {
    const int warp = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, lv, off);
        const int   oi = __shfl_xor_sync(0xFFFFFFFFu, li, off);
        if (ov < lv) { lv = ov; li = oi; }
    }
    if (lane == 0) { s_wv[warp] = lv; s_wi[warp] = li; }
    __syncthreads();
    if (tid == 0) {
        float bv = 0.0f; int bi = -1;
        for (int w = 0; w < 8; ++w) if (s_wv[w] < bv) { bv = s_wv[w]; bi = s_wi[w]; }
        *s_out_v = bv; *s_out_i = bi;
    }
    __syncthreads();
}

static __device__ __forceinline__ float aitvl_blk256_quad_err(
        const float * __restrict__ H_blk,
        const float * s_u,
        const float * s_y,
        float d,
        float * s_r,
        float * s_red,
        int tid) {
    s_r[tid] = fmaf(d, s_u[tid], -s_y[tid]);
    __syncthreads();
    const float * Hc = H_blk + (size_t) tid * 256u;
    float acc = 0.0f;
    for (int j = 0; j < 256; ++j) acc = fmaf(Hc[j], s_r[j], acc);
    float v = s_r[tid] * acc;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = v;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = tot;
    }
    __syncthreads();
    const float out = s_red[0];
    __syncthreads();
    return out;
}

// Block-256 shifted-target beam re-encoder for AIT2V (blk >= 1).
// Runs backward-stepping beam directly on LDLQ-shifted Y_blk with left boundary bytes [0..2]
// locked to block (blk - 1) and right overlap locked to block (blk + 1) (or free tail on last block).
// Monotonic guard commits only when exact quadratic error (d*u - Y_blk)^T H_blk (d*u - Y_blk) strictly drops.
template <int M_BEAM, int T_PER_P, int ITERS_THR>
static __global__ void __launch_bounds__(256) k_ait2v_enc_blk_shifted(
        const float * __restrict__ Y_blk,   // [M, 256]
        const float * __restrict__ H_blk,   // [256, 256]
        const float * __restrict__ col_w,   // [K] (nullable fallback if H diag <= 0)
        const float * __restrict__ d_row,   // [M]
        uint8_t     * __restrict__ w_out,
        uint16_t    * __restrict__ bp_par,  // [nr, 64, M_BEAM]
        uint8_t     * __restrict__ bp_b,    // [nr, 64, M_BEAM]
        int M, int K, int blk, int row_off,
        int exp_rows = 0, int cw_stride = 0, int h_stride = 0) {
    constexpr int BLOCK = 256;
    constexpr int NC = M_BEAM * T_PER_P;
    static_assert(T_PER_P == 4, "specialized for T_PER_P == 4");

    const int lr  = blockIdx.x;
    const int row = row_off + lr;
    if (row >= M) return;
    if (H_blk) H_blk += aitvl_exp_off(row, exp_rows, h_stride);
    if (col_w) col_w += aitvl_exp_off(row, exp_rows, cw_stride);
    const float d = d_row[row];
    if (d <= 0.0f) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n_blk = K / 256, n_steps = K / 4, s0 = blk * 64;
    const bool is_last_blk = (blk + 1 == n_blk);
    const size_t pay_b = (size_t) 16 * (size_t) n_steps;
    const size_t slab_b = pay_b + 96u;
    const int slab = row >> 4, r_loc = row & 15;
    uint8_t  * slab_ptr = w_out + (size_t) slab * slab_b;
    uint8_t  * wr_all   = slab_ptr + (size_t) r_loc * (size_t) n_steps;
    uint32_t * tails    = reinterpret_cast<uint32_t *>(slab_ptr + pay_b);
    const uint32_t old_tail = tails[r_loc];

    extern __shared__ uint8_t dyn_smem[];
    uint32_t * st_cur  = reinterpret_cast<uint32_t *>(dyn_smem);
    uint32_t * st_nxt  = st_cur + M_BEAM;
    float    * co_cur  = reinterpret_cast<float *>(st_nxt + M_BEAM);
    float    * co_nxt  = co_cur + M_BEAM;
    float    * cand_c  = co_nxt + M_BEAM;
    uint32_t * cand_st = reinterpret_cast<uint32_t *>(cand_c + NC);
    uint16_t * cand_p  = reinterpret_cast<uint16_t *>(cand_st + NC);
    uint8_t  * cand_b  = reinterpret_cast<uint8_t *>(cand_p + NC);

    __shared__ uint8_t  s_sym_old[68], s_sym_new[68];
    __shared__ float    s_u[256], s_y[256], s_r[256], s_w[256];
    __shared__ float    s_mn[8], s_mx[8], thr_lo, thr_hi, s_base_c, s_J_old, s_J_new;
    __shared__ int      s_cnt, s_out, s_n_cur;
    __shared__ uint32_t s_new_tail;

    if (tid < 64) s_sym_old[tid] = wr_all[s0 + tid];
    if (tid < 3) {
        const int gs = s0 + 64 + tid;
        s_sym_old[64 + tid] = (gs < n_steps) ? wr_all[gs] : (uint8_t) ((old_tail >> (tid * 8)) & 0xFFu);
    }
    s_y[tid] = Y_blk[(size_t) row * 256u + (size_t) tid];
    const float hdiag = fmaxf(0.0f, H_blk[(size_t) tid * 256u + (size_t) tid]);
    float dsum = hdiag;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dsum += __shfl_xor_sync(0xFFFFFFFFu, dsum, off);
    if (lane == 0) s_mn[warp] = dsum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_mn[w];
        s_base_c = (tot > 0.0f) ? (256.0f / tot) : 0.0f;
    }
    __syncthreads();
    s_w[tid] = (s_base_c > 0.0f) ? (hdiag * s_base_c) : (col_w ? col_w[(size_t) blk * 256u + (size_t) tid] : 1.0f);

    if (tid < 64) {
        const uint32_t st = (uint32_t) s_sym_old[tid]
                          | ((uint32_t) s_sym_old[tid + 1] << 8)
                          | ((uint32_t) s_sym_old[tid + 2] << 16)
                          | ((uint32_t) s_sym_old[tid + 3] << 24);
        const uint32_t q = dev_ait2v_q4(st);
        #pragma unroll
        for (int j = 0; j < 4; ++j) s_u[tid * 4 + j] = (float) ((q >> (8 * j)) & 0xFFu) - AIT2V_CENTRE;
    }
    __syncthreads();
    const float j_old = aitvl_blk256_quad_err(H_blk, s_u, s_y, d, s_r, s_mn, tid);
    if (tid == 0) s_J_old = j_old;

    const float inv_s = 1.0f / d;
    uint16_t * bp_p  = bp_par + (size_t) lr * 64u * M_BEAM;
    uint8_t  * bp_by = bp_b   + (size_t) lr * 64u * M_BEAM;

    if (is_last_blk) {
        for (int i = tid; i < M_BEAM; i += BLOCK) {
            st_cur[i] = (uint32_t) i * 0x01010101u;
            co_cur[i] = (i == 0) ? 0.0f : 1e-4f * (float) i;
        }
        if (tid == 0) { s_n_cur = M_BEAM; s_base_c = 0.0f; }
    } else {
        if (tid == 0) {
            st_cur[0] = (uint32_t) s_sym_old[64]
                      | ((uint32_t) s_sym_old[65] << 8)
                      | ((uint32_t) s_sym_old[66] << 16);
            co_cur[0] = 0.0f;
            s_n_cur   = 1;
            s_base_c  = 0.0f;
        }
    }
    __syncthreads();

    for (int t = 0; t < 64; ++t) {
        const int ls = 63 - t;
        const bool is_forced = (ls < 3);
        const int n_cur = s_n_cur;
        const int n_cand = is_forced ? n_cur : (n_cur * T_PER_P);
        const float t0 = s_y[ls * 4 + 0] * inv_s, t1 = s_y[ls * 4 + 1] * inv_s;
        const float t2 = s_y[ls * 4 + 2] * inv_s, t3 = s_y[ls * 4 + 3] * inv_s;
        const float w0 = s_w[ls * 4 + 0], w1 = s_w[ls * 4 + 1];
        const float w2 = s_w[ls * 4 + 2], w3 = s_w[ls * 4 + 3];
        const float base_c = s_base_c;
        const uint32_t forced_b = is_forced ? (uint32_t) s_sym_old[ls] : 0u;

        for (int p = tid; p < n_cur; p += BLOCK) {
            const uint32_t ps_sh = st_cur[p] << 8;
            const float pc = co_cur[p] - base_c;
            if (is_forced) {
                const uint32_t nst = ps_sh | forced_b;
                const uint32_t q   = dev_ait2v_q4(nst);
                const float d0 = t0 - ((float) ( q        & 0xFFu) - AIT2V_CENTRE);
                const float d1 = t1 - ((float) ((q >>  8) & 0xFFu) - AIT2V_CENTRE);
                const float d2 = t2 - ((float) ((q >> 16) & 0xFFu) - AIT2V_CENTRE);
                const float d3 = t3 - ((float) ((q >> 24) & 0xFFu) - AIT2V_CENTRE);
                const float c  = fmaf(w3 * d3, d3, fmaf(w2 * d2, d2, fmaf(w1 * d1, d1, fmaf(w0 * d0, d0, pc))));
                cand_c[p]  = c;
                cand_st[p] = nst;
                cand_p[p]  = (uint16_t) p;
                cand_b[p]  = (uint8_t) forced_b;
            } else {
                float bc0 = 1e30f, bc1 = 1e30f, bc2 = 1e30f, bc3 = 1e30f;
                uint32_t bs0 = 0u, bs1 = 0u, bs2 = 0u, bs3 = 0u;
                uint8_t  bb0 = 0u, bb1 = 0u, bb2 = 0u, bb3 = 0u;
                for (uint32_t b = 0; b < 256u; ++b) {
                    const uint32_t nst = ps_sh | b;
                    const uint32_t q   = dev_ait2v_q4(nst);
                    const float d0 = t0 - ((float) ( q        & 0xFFu) - AIT2V_CENTRE);
                    const float d1 = t1 - ((float) ((q >>  8) & 0xFFu) - AIT2V_CENTRE);
                    const float d2 = t2 - ((float) ((q >> 16) & 0xFFu) - AIT2V_CENTRE);
                    const float d3 = t3 - ((float) ((q >> 24) & 0xFFu) - AIT2V_CENTRE);
                    const float c  = fmaf(w3 * d3, d3, fmaf(w2 * d2, d2, fmaf(w1 * d1, d1, fmaf(w0 * d0, d0, pc))));
                    ait2v_ins4(c, nst, (uint8_t) b,
                               bc0, bc1, bc2, bc3, bs0, bs1, bs2, bs3, bb0, bb1, bb2, bb3);
                }
                const int idx0 = p * 4;
                cand_c[idx0 + 0] = bc0; cand_st[idx0 + 0] = bs0; cand_p[idx0 + 0] = (uint16_t) p; cand_b[idx0 + 0] = bb0;
                cand_c[idx0 + 1] = bc1; cand_st[idx0 + 1] = bs1; cand_p[idx0 + 1] = (uint16_t) p; cand_b[idx0 + 1] = bb1;
                cand_c[idx0 + 2] = bc2; cand_st[idx0 + 2] = bs2; cand_p[idx0 + 2] = (uint16_t) p; cand_b[idx0 + 2] = bb2;
                cand_c[idx0 + 3] = bc3; cand_st[idx0 + 3] = bs3; cand_p[idx0 + 3] = (uint16_t) p; cand_b[idx0 + 3] = bb3;
            }
        }
        __syncthreads();

        float lmn = 1e30f, lmx = -1e30f;
        for (int i = tid; i < n_cand; i += BLOCK) { const float v = cand_c[i]; lmn = fminf(lmn, v); lmx = fmaxf(lmx, v); }
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) {
            lmn = fminf(lmn, __shfl_xor_sync(0xFFFFFFFFu, lmn, sh));
            lmx = fmaxf(lmx, __shfl_xor_sync(0xFFFFFFFFu, lmx, sh));
        }
        if (lane == 0) { s_mn[warp] = lmn; s_mx[warp] = lmx; }
        __syncthreads();
        if (tid == 0) {
            float mn = s_mn[0], mx = s_mx[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) { mn = fminf(mn, s_mn[w]); mx = fmaxf(mx, s_mx[w]); }
            thr_lo = mn; thr_hi = mx; s_base_c = mn;
        }
        __syncthreads();
        const float mn_all = s_base_c;

        if (n_cand <= M_BEAM) {
            for (int i = tid; i < n_cand; i += BLOCK) {
                st_cur[i] = cand_st[i];
                co_cur[i] = cand_c[i] - mn_all;
                bp_p[(size_t) t * M_BEAM + i]  = cand_p[i];
                bp_by[(size_t) t * M_BEAM + i] = cand_b[i];
            }
            if (tid == 0) { s_n_cur = n_cand; s_base_c = 0.0f; }
            __syncthreads();
        } else {
            for (int it = 0; it < ITERS_THR; ++it) {
                if (tid == 0) s_cnt = 0;
                __syncthreads();
                const float mid = 0.5f * (thr_lo + thr_hi);
                int lc = 0;
                for (int i = tid; i < n_cand; i += BLOCK) lc += (cand_c[i] <= mid);
                #pragma unroll
                for (int sh = 16; sh > 0; sh >>= 1) lc += __shfl_xor_sync(0xFFFFFFFFu, lc, sh);
                if (lane == 0 && lc) atomicAdd(&s_cnt, lc);
                __syncthreads();
                if (tid == 0) { if (s_cnt >= M_BEAM) thr_hi = mid; else thr_lo = mid; }
                __syncthreads();
            }
            if (tid == 0) s_out = 0;
            __syncthreads();
            const float cut = thr_hi;
            for (int i = tid; i < n_cand; i += BLOCK) {
                if (cand_c[i] < cut) {
                    const int pos = atomicAdd(&s_out, 1);
                    if (pos < M_BEAM) {
                        st_nxt[pos] = cand_st[i]; co_nxt[pos] = cand_c[i];
                        bp_p[(size_t) t * M_BEAM + pos] = cand_p[i]; bp_by[(size_t) t * M_BEAM + pos] = cand_b[i];
                    }
                }
            }
            __syncthreads();
            const int cur_out = s_out;
            __syncthreads();
            if (cur_out < M_BEAM) {
                for (int i = tid; i < n_cand; i += BLOCK) {
                    if (cand_c[i] == cut) {
                        const int pos = atomicAdd(&s_out, 1);
                        if (pos < M_BEAM) {
                            st_nxt[pos] = cand_st[i]; co_nxt[pos] = cand_c[i];
                            bp_p[(size_t) t * M_BEAM + pos] = cand_p[i]; bp_by[(size_t) t * M_BEAM + pos] = cand_b[i];
                        }
                    }
                }
                __syncthreads();
            }
            const int n_next = min(s_out, M_BEAM);
            for (int i = tid; i < n_next; i += BLOCK) {
                st_cur[i] = st_nxt[i];
                co_cur[i] = co_nxt[i] - mn_all;
            }
            if (tid == 0) { s_n_cur = n_next; s_base_c = 0.0f; }
            __syncthreads();
        }
    }

    if (tid == 0) {
        const int n_fin = s_n_cur;
        int best = 0; float bc = co_cur[0];
        for (int i = 1; i < n_fin; ++i) if (co_cur[i] < bc) { bc = co_cur[i]; best = i; }
        int cur = best;
        for (int t = 63; t >= 0; --t) {
            s_sym_new[63 - t] = bp_by[(size_t) t * M_BEAM + cur];
            cur = bp_p[(size_t) t * M_BEAM + cur];
        }
        if (is_last_blk) {
            const uint32_t nt = ((uint32_t) cur * 0x01010101u) & 0x00FFFFFFu;
            s_new_tail = nt;
            s_sym_new[64] = (uint8_t) (nt & 0xFFu);
            s_sym_new[65] = (uint8_t) ((nt >> 8) & 0xFFu);
            s_sym_new[66] = (uint8_t) ((nt >> 16) & 0xFFu);
        } else {
            s_new_tail = old_tail;
            s_sym_new[64] = s_sym_old[64];
            s_sym_new[65] = s_sym_old[65];
            s_sym_new[66] = s_sym_old[66];
        }
    }
    __syncthreads();

    if (tid < 64) {
        const uint32_t st = (uint32_t) s_sym_new[tid]
                          | ((uint32_t) s_sym_new[tid + 1] << 8)
                          | ((uint32_t) s_sym_new[tid + 2] << 16)
                          | ((uint32_t) s_sym_new[tid + 3] << 24);
        const uint32_t q = dev_ait2v_q4(st);
        #pragma unroll
        for (int j = 0; j < 4; ++j) s_u[tid * 4 + j] = (float) ((q >> (8 * j)) & 0xFFu) - AIT2V_CENTRE;
    }
    __syncthreads();
    const float j_new = aitvl_blk256_quad_err(H_blk, s_u, s_y, d, s_r, s_mn, tid);
    if (tid == 0) s_J_new = j_new;
    __syncthreads();

    if (s_J_new < s_J_old - 1e-11f * fmaxf(1.0f, fabsf(s_J_old))) {
        if (tid >= 3 && tid < 64) wr_all[s0 + tid] = s_sym_new[tid];
        if (tid == 0 && is_last_blk) tails[r_loc] = s_new_tail;
    }
}

// Block-256 shifted-target beam re-encoder for AIT2V with EXACT intra-block reverse-Cholesky LDLQ feedback.
// Minimizes sum_i D_i * ((u_i - y_i/d) + sum_{j>i} U_{ij} (u_j - y_j/d))^2 = (1/d^2) (d*u - y)^T H_blk (d*u - y).
// Supports blk == 0 (no forced left overlap bytes), interior blocks (bytes [0..2] locked), and last block (free tail).
// Monotonic guard commits only when exact quadratic error (d*u - Y_blk)^T H_blk (d*u - Y_blk) strictly drops.
template <int M_BEAM, int T_PER_P, int ITERS_THR>
static __global__ void __launch_bounds__(256) k_ait2v_enc_blk_shifted_ldlq(
        const float * __restrict__ Y_blk,   // [M, 256]
        const float * __restrict__ H_blk,   // [256, 256]
        const float * __restrict__ U_blk,   // [256, 256] unit upper-triangular (from H_blk = L L^T)
        const float * __restrict__ D_blk,   // [256] D_i = L_{ii}^2
        const float * __restrict__ col_w,   // [K] (unused unless D sum == 0)
        const float * __restrict__ d_row,   // [M]
        uint8_t     * __restrict__ w_out,
        uint16_t    * __restrict__ bp_par,  // [nr, 64, M_BEAM]
        uint8_t     * __restrict__ bp_b,    // [nr, 64, M_BEAM]
        uint32_t    * __restrict__ bp_q,    // [nr, 64, M_BEAM] exact quantized u4 bytes per step
        int M, int K, int blk, int row_off,
        int exp_rows = 0, int cw_stride = 0, int h_stride = 0, size_t ub_stride = 0, size_t db_stride = 0) {
    constexpr int BLOCK = 256;
    constexpr int NC = M_BEAM * T_PER_P;
    static_assert(T_PER_P == 4, "specialized for T_PER_P == 4");
    static_assert(M_BEAM == BLOCK, "1:1 thread-to-parent ancestor walk");

    const int lr  = blockIdx.x;
    const int row = row_off + lr;
    if (row >= M) return;
    if (H_blk) H_blk += aitvl_exp_off(row, exp_rows, h_stride);
    if (U_blk) U_blk += aitvl_exp_off(row, exp_rows, ub_stride);
    if (D_blk) D_blk += aitvl_exp_off(row, exp_rows, db_stride);
    if (col_w) col_w += aitvl_exp_off(row, exp_rows, cw_stride);
    const float d = d_row[row];
    if (d <= 0.0f) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n_blk = K / 256, n_steps = K / 4, s0 = blk * 64;
    const bool is_first_blk = (blk == 0);
    const bool is_last_blk  = (blk + 1 == n_blk);
    const size_t pay_b  = (size_t) 16 * (size_t) n_steps;
    const size_t slab_b = pay_b + 96u;
    const int slab = row >> 4, r_loc = row & 15;
    uint8_t  * slab_ptr = w_out + (size_t) slab * slab_b;
    uint8_t  * wr_all   = slab_ptr + (size_t) r_loc * (size_t) n_steps;
    uint32_t * tails    = reinterpret_cast<uint32_t *>(slab_ptr + pay_b);
    const uint32_t old_tail = tails[r_loc];

    extern __shared__ uint8_t dyn_smem[];
    uint32_t * st_cur  = reinterpret_cast<uint32_t *>(dyn_smem);
    uint32_t * st_nxt  = st_cur + M_BEAM;
    float    * co_cur  = reinterpret_cast<float *>(st_nxt + M_BEAM);
    float    * co_nxt  = co_cur + M_BEAM;
    float    * cand_c  = co_nxt + M_BEAM;
    uint32_t * cand_st = reinterpret_cast<uint32_t *>(cand_c + NC);
    uint32_t * cand_q  = cand_st + NC;
    uint16_t * cand_p  = reinterpret_cast<uint16_t *>(cand_q + NC);
    uint8_t  * cand_b  = reinterpret_cast<uint8_t *>(cand_p + NC);

    __shared__ uint8_t  s_sym_old[68], s_sym_new[68];
    __shared__ float    s_u[256], s_y[256], s_r[256], s_t[256], s_w[256], s_Urow[4][256];
    __shared__ float    s_mn[8], s_mx[8], thr_lo, thr_hi, s_base_c, s_J_old, s_J_new;
    __shared__ int      s_cnt, s_out, s_n_cur;
    __shared__ uint32_t s_new_tail;

    if (tid < 64) s_sym_old[tid] = wr_all[s0 + tid];
    if (tid < 3) {
        const int gs = s0 + 64 + tid;
        s_sym_old[64 + tid] = (gs < n_steps) ? wr_all[gs] : (uint8_t) ((old_tail >> (tid * 8)) & 0xFFu);
    }
    const float inv_s = 1.0f / d;
    const float yv = Y_blk[(size_t) row * 256u + (size_t) tid];
    s_y[tid] = yv;
    s_t[tid] = yv * inv_s;

    const float d_val = fmaxf(0.0f, D_blk[tid]);
    float dsum = d_val;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dsum += __shfl_xor_sync(0xFFFFFFFFu, dsum, off);
    if (lane == 0) s_mn[warp] = dsum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_mn[w];
        s_base_c = (tot > 0.0f) ? (256.0f / tot) : 0.0f;
    }
    __syncthreads();
    const bool use_ldlq = (s_base_c > 0.0f);
    s_w[tid] = use_ldlq ? (d_val * s_base_c) : (col_w ? col_w[(size_t) blk * 256u + (size_t) tid] : 1.0f);

    if (tid < 64) {
        const uint32_t st = (uint32_t) s_sym_old[tid]
                          | ((uint32_t) s_sym_old[tid + 1] << 8)
                          | ((uint32_t) s_sym_old[tid + 2] << 16)
                          | ((uint32_t) s_sym_old[tid + 3] << 24);
        const uint32_t q = dev_ait2v_q4(st);
        #pragma unroll
        for (int j = 0; j < 4; ++j) s_u[tid * 4 + j] = (float) ((q >> (8 * j)) & 0xFFu) - AIT2V_CENTRE;
    }
    __syncthreads();
    const float j_old = aitvl_blk256_quad_err(H_blk, s_u, s_y, d, s_r, s_mn, tid);
    if (tid == 0) s_J_old = j_old;

    uint16_t * bp_p  = bp_par + (size_t) lr * 64u * M_BEAM;
    uint8_t  * bp_by = bp_b   + (size_t) lr * 64u * M_BEAM;
    uint32_t * bp_q4 = bp_q   + (size_t) lr * 64u * M_BEAM;

    if (is_last_blk) {
        st_cur[tid] = (uint32_t) tid * 0x01010101u;
        co_cur[tid] = (tid == 0) ? 0.0f : 1e-4f * (float) tid;
        if (tid == 0) { s_n_cur = M_BEAM; s_base_c = 0.0f; }
    } else {
        if (tid == 0) {
            st_cur[0] = (uint32_t) s_sym_old[64]
                      | ((uint32_t) s_sym_old[65] << 8)
                      | ((uint32_t) s_sym_old[66] << 16);
            co_cur[0] = 0.0f;
            s_n_cur   = 1;
            s_base_c  = 0.0f;
        }
    }
    __syncthreads();

    for (int t = 0; t < 64; ++t) {
        const int ls = 63 - t;
        const int i0 = ls * 4;
        const bool is_forced = (!is_first_blk && ls < 3);
        const int n_cur = s_n_cur;
        const int n_cand = is_forced ? n_cur : (n_cur * T_PER_P);

        // Collaboratively load the 4 upper-triangular rows U[i0 + 0..3, 0..255] into SMEM.
        if (use_ldlq) {
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                s_Urow[m][tid] = U_blk[(size_t) (i0 + m) * 256u + (size_t) tid];
            }
        }
        __syncthreads();

        const float t0 = s_t[i0 + 0], t1 = s_t[i0 + 1];
        const float t2 = s_t[i0 + 2], t3 = s_t[i0 + 3];
        const float w0 = s_w[i0 + 0], w1 = s_w[i0 + 1];
        const float w2 = s_w[i0 + 2], w3 = s_w[i0 + 3];
        const float u01 = use_ldlq ? s_Urow[0][i0 + 1] : 0.0f;
        const float u02 = use_ldlq ? s_Urow[0][i0 + 2] : 0.0f;
        const float u03 = use_ldlq ? s_Urow[0][i0 + 3] : 0.0f;
        const float u12 = use_ldlq ? s_Urow[1][i0 + 2] : 0.0f;
        const float u13 = use_ldlq ? s_Urow[1][i0 + 3] : 0.0f;
        const float u23 = use_ldlq ? s_Urow[2][i0 + 3] : 0.0f;
        const float base_c = s_base_c;
        const uint32_t forced_b = is_forced ? (uint32_t) s_sym_old[ls] : 0u;

        if (tid < n_cur) {
            const int p = tid;
            // Exact reverse-Cholesky shift from already-decided columns j >= 4*(ls + 1).
            float pm0 = 0.0f, pm1 = 0.0f, pm2 = 0.0f, pm3 = 0.0f;
            if (use_ldlq) {
                int cur = p;
                for (int k = t - 1; k >= 0; --k) {
                    const int j0 = (63 - k) * 4;
                    const uint32_t q4 = bp_q4[(size_t) k * M_BEAM + (size_t) cur];
                    const float r0 = ((float) ( q4        & 0xFFu) - AIT2V_CENTRE) - s_t[j0 + 0];
                    const float r1 = ((float) ((q4 >>  8) & 0xFFu) - AIT2V_CENTRE) - s_t[j0 + 1];
                    const float r2 = ((float) ((q4 >> 16) & 0xFFu) - AIT2V_CENTRE) - s_t[j0 + 2];
                    const float r3 = ((float) ((q4 >> 24) & 0xFFu) - AIT2V_CENTRE) - s_t[j0 + 3];
                    pm0 = fmaf(s_Urow[0][j0 + 0], r0, fmaf(s_Urow[0][j0 + 1], r1, fmaf(s_Urow[0][j0 + 2], r2, fmaf(s_Urow[0][j0 + 3], r3, pm0))));
                    pm1 = fmaf(s_Urow[1][j0 + 0], r0, fmaf(s_Urow[1][j0 + 1], r1, fmaf(s_Urow[1][j0 + 2], r2, fmaf(s_Urow[1][j0 + 3], r3, pm1))));
                    pm2 = fmaf(s_Urow[2][j0 + 0], r0, fmaf(s_Urow[2][j0 + 1], r1, fmaf(s_Urow[2][j0 + 2], r2, fmaf(s_Urow[2][j0 + 3], r3, pm2))));
                    pm3 = fmaf(s_Urow[3][j0 + 0], r0, fmaf(s_Urow[3][j0 + 1], r1, fmaf(s_Urow[3][j0 + 2], r2, fmaf(s_Urow[3][j0 + 3], r3, pm3))));
                    cur = (int) bp_p[(size_t) k * M_BEAM + (size_t) cur];
                }
            }
            const float o0 = pm0 - t0;
            const float o1 = pm1 - t1;
            const float o2 = pm2 - t2;
            const float o3 = pm3 - t3;

            const uint32_t ps_sh = st_cur[p] << 8;
            const float pc = co_cur[p] - base_c;
            if (is_forced) {
                const uint32_t nst = ps_sh | forced_b;
                const uint32_t q   = dev_ait2v_q4(nst);
                const float u0 = (float) ( q        & 0xFFu) - AIT2V_CENTRE;
                const float u1 = (float) ((q >>  8) & 0xFFu) - AIT2V_CENTRE;
                const float u2 = (float) ((q >> 16) & 0xFFu) - AIT2V_CENTRE;
                const float u3 = (float) ((q >> 24) & 0xFFu) - AIT2V_CENTRE;
                const float r1 = u1 - t1, r2 = u2 - t2, r3 = u3 - t3;
                const float z3 = u3 + o3;
                const float z2 = fmaf(u23, r3, u2 + o2);
                const float z1 = fmaf(u13, r3, fmaf(u12, r2, u1 + o1));
                const float z0 = fmaf(u03, r3, fmaf(u02, r2, fmaf(u01, r1, u0 + o0)));
                const float c  = fmaf(w3 * z3, z3, fmaf(w2 * z2, z2, fmaf(w1 * z1, z1, fmaf(w0 * z0, z0, pc))));
                cand_c[p]  = c;
                cand_st[p] = nst;
                cand_q[p]  = q;
                cand_p[p]  = (uint16_t) p;
                cand_b[p]  = (uint8_t) forced_b;
            } else {
                float bc0 = 1e30f, bc1 = 1e30f, bc2 = 1e30f, bc3 = 1e30f;
                uint32_t bs0 = 0u, bs1 = 0u, bs2 = 0u, bs3 = 0u;
                uint8_t  bb0 = 0u, bb1 = 0u, bb2 = 0u, bb3 = 0u;
                for (uint32_t b = 0; b < 256u; ++b) {
                    const uint32_t nst = ps_sh | b;
                    const uint32_t q   = dev_ait2v_q4(nst);
                    const float u0 = (float) ( q        & 0xFFu) - AIT2V_CENTRE;
                    const float u1 = (float) ((q >>  8) & 0xFFu) - AIT2V_CENTRE;
                    const float u2 = (float) ((q >> 16) & 0xFFu) - AIT2V_CENTRE;
                    const float u3 = (float) ((q >> 24) & 0xFFu) - AIT2V_CENTRE;
                    const float r1 = u1 - t1, r2 = u2 - t2, r3 = u3 - t3;
                    const float z3 = u3 + o3;
                    const float z2 = fmaf(u23, r3, u2 + o2);
                    const float z1 = fmaf(u13, r3, fmaf(u12, r2, u1 + o1));
                    const float z0 = fmaf(u03, r3, fmaf(u02, r2, fmaf(u01, r1, u0 + o0)));
                    const float c  = fmaf(w3 * z3, z3, fmaf(w2 * z2, z2, fmaf(w1 * z1, z1, fmaf(w0 * z0, z0, pc))));
                    ait2v_ins4(c, nst, (uint8_t) b,
                               bc0, bc1, bc2, bc3, bs0, bs1, bs2, bs3, bb0, bb1, bb2, bb3);
                }
                const int idx0 = p * 4;
                cand_c[idx0 + 0] = bc0; cand_st[idx0 + 0] = bs0; cand_q[idx0 + 0] = dev_ait2v_q4(bs0); cand_p[idx0 + 0] = (uint16_t) p; cand_b[idx0 + 0] = bb0;
                cand_c[idx0 + 1] = bc1; cand_st[idx0 + 1] = bs1; cand_q[idx0 + 1] = dev_ait2v_q4(bs1); cand_p[idx0 + 1] = (uint16_t) p; cand_b[idx0 + 1] = bb1;
                cand_c[idx0 + 2] = bc2; cand_st[idx0 + 2] = bs2; cand_q[idx0 + 2] = dev_ait2v_q4(bs2); cand_p[idx0 + 2] = (uint16_t) p; cand_b[idx0 + 2] = bb2;
                cand_c[idx0 + 3] = bc3; cand_st[idx0 + 3] = bs3; cand_q[idx0 + 3] = dev_ait2v_q4(bs3); cand_p[idx0 + 3] = (uint16_t) p; cand_b[idx0 + 3] = bb3;
            }
        }
        __syncthreads();

        float lmn = 1e30f, lmx = -1e30f;
        for (int i = tid; i < n_cand; i += BLOCK) { const float v = cand_c[i]; lmn = fminf(lmn, v); lmx = fmaxf(lmx, v); }
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) {
            lmn = fminf(lmn, __shfl_xor_sync(0xFFFFFFFFu, lmn, sh));
            lmx = fmaxf(lmx, __shfl_xor_sync(0xFFFFFFFFu, lmx, sh));
        }
        if (lane == 0) { s_mn[warp] = lmn; s_mx[warp] = lmx; }
        __syncthreads();
        if (tid == 0) {
            float mn = s_mn[0], mx = s_mx[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) { mn = fminf(mn, s_mn[w]); mx = fmaxf(mx, s_mx[w]); }
            thr_lo = mn; thr_hi = mx; s_base_c = mn;
        }
        __syncthreads();
        const float mn_all = s_base_c;

        if (n_cand <= M_BEAM) {
            for (int i = tid; i < n_cand; i += BLOCK) {
                st_cur[i] = cand_st[i];
                co_cur[i] = cand_c[i] - mn_all;
                bp_p[(size_t) t * M_BEAM + i]  = cand_p[i];
                bp_by[(size_t) t * M_BEAM + i] = cand_b[i];
                bp_q4[(size_t) t * M_BEAM + i] = cand_q[i];
            }
            if (tid == 0) { s_n_cur = n_cand; s_base_c = 0.0f; }
            __syncthreads();
        } else {
            for (int it = 0; it < ITERS_THR; ++it) {
                if (tid == 0) s_cnt = 0;
                __syncthreads();
                const float mid = 0.5f * (thr_lo + thr_hi);
                int lc = 0;
                for (int i = tid; i < n_cand; i += BLOCK) lc += (cand_c[i] <= mid);
                #pragma unroll
                for (int sh = 16; sh > 0; sh >>= 1) lc += __shfl_xor_sync(0xFFFFFFFFu, lc, sh);
                if (lane == 0 && lc) atomicAdd(&s_cnt, lc);
                __syncthreads();
                if (tid == 0) { if (s_cnt >= M_BEAM) thr_hi = mid; else thr_lo = mid; }
                __syncthreads();
            }
            if (tid == 0) s_out = 0;
            __syncthreads();
            const float cut = thr_hi;
            for (int i = tid; i < n_cand; i += BLOCK) {
                if (cand_c[i] < cut) {
                    const int pos = atomicAdd(&s_out, 1);
                    if (pos < M_BEAM) {
                        st_nxt[pos] = cand_st[i]; co_nxt[pos] = cand_c[i];
                        bp_p[(size_t) t * M_BEAM + pos]  = cand_p[i];
                        bp_by[(size_t) t * M_BEAM + pos] = cand_b[i];
                        bp_q4[(size_t) t * M_BEAM + pos] = cand_q[i];
                    }
                }
            }
            __syncthreads();
            const int cur_out = s_out;
            __syncthreads();
            if (cur_out < M_BEAM) {
                for (int i = tid; i < n_cand; i += BLOCK) {
                    if (cand_c[i] == cut) {
                        const int pos = atomicAdd(&s_out, 1);
                        if (pos < M_BEAM) {
                            st_nxt[pos] = cand_st[i]; co_nxt[pos] = cand_c[i];
                            bp_p[(size_t) t * M_BEAM + pos]  = cand_p[i];
                            bp_by[(size_t) t * M_BEAM + pos] = cand_b[i];
                            bp_q4[(size_t) t * M_BEAM + pos] = cand_q[i];
                        }
                    }
                }
                __syncthreads();
            }
            const int n_next = min(s_out, M_BEAM);
            for (int i = tid; i < n_next; i += BLOCK) {
                st_cur[i] = st_nxt[i];
                co_cur[i] = co_nxt[i] - mn_all;
            }
            if (tid == 0) { s_n_cur = n_next; s_base_c = 0.0f; }
            __syncthreads();
        }
    }

    if (tid == 0) {
        const int n_fin = s_n_cur;
        int best = 0; float bc = co_cur[0];
        for (int i = 1; i < n_fin; ++i) if (co_cur[i] < bc) { bc = co_cur[i]; best = i; }
        int cur = best;
        for (int t = 63; t >= 0; --t) {
            s_sym_new[63 - t] = bp_by[(size_t) t * M_BEAM + cur];
            cur = bp_p[(size_t) t * M_BEAM + cur];
        }
        if (is_last_blk) {
            const uint32_t nt = ((uint32_t) cur * 0x01010101u) & 0x00FFFFFFu;
            s_new_tail = nt;
            s_sym_new[64] = (uint8_t) (nt & 0xFFu);
            s_sym_new[65] = (uint8_t) ((nt >> 8) & 0xFFu);
            s_sym_new[66] = (uint8_t) ((nt >> 16) & 0xFFu);
        } else {
            s_new_tail = old_tail;
            s_sym_new[64] = s_sym_old[64];
            s_sym_new[65] = s_sym_old[65];
            s_sym_new[66] = s_sym_old[66];
        }
    }
    __syncthreads();

    if (tid < 64) {
        const uint32_t st = (uint32_t) s_sym_new[tid]
                          | ((uint32_t) s_sym_new[tid + 1] << 8)
                          | ((uint32_t) s_sym_new[tid + 2] << 16)
                          | ((uint32_t) s_sym_new[tid + 3] << 24);
        const uint32_t q = dev_ait2v_q4(st);
        #pragma unroll
        for (int j = 0; j < 4; ++j) s_u[tid * 4 + j] = (float) ((q >> (8 * j)) & 0xFFu) - AIT2V_CENTRE;
    }
    __syncthreads();
    const float j_new = aitvl_blk256_quad_err(H_blk, s_u, s_y, d, s_r, s_mn, tid);
    if (tid == 0) s_J_new = j_new;
    __syncthreads();

    if (s_J_new < s_J_old - 1e-11f * fmaxf(1.0f, fabsf(s_J_old))) {
        const int wr_lo = is_first_blk ? 0 : 3;
        if (tid >= wr_lo && tid < 64) wr_all[s0 + tid] = s_sym_new[tid];
        if (tid == 0 && is_last_blk) tails[r_loc] = s_new_tail;
    }
}

// Block-256 shifted-target beam re-encoder for AIT1.75V (blk >= 1).
// Runs backward-stepping 3-bit coarse beam directly on LDLQ-shifted Y_blk with left boundary
// symbols [0..5] locked to block (blk - 1) and right overlap locked to block (blk + 1) (or free tail).
// Monotonic guard commits only when exact quadratic error (d*u - Y_blk)^T H_blk (d*u - Y_blk) strictly drops.
// Reuses s_seen[4096] for temporary s_u/s_y/s_r before/after the beam so M_BEAM<=512 stays <=48 KiB SMEM.
template <int M_BEAM, int T_PER_P, int ITERS_THR>
static __global__ void __launch_bounds__(256) k_ait175v_enc_blk_shifted(
        const float * __restrict__ Y_blk,   // [M, 256]
        const float * __restrict__ H_blk,   // [256, 256]
        const float * __restrict__ col_w,   // [K] (nullable fallback if H diag <= 0)
        const float * __restrict__ d_row,   // [M]
        uint8_t     * __restrict__ W_base,
        uint16_t    * __restrict__ bp_p_buf, // [nr, 64, M_BEAM]
        uint8_t     * __restrict__ bp_s_buf, // [nr, 64, M_BEAM]
        int M, int K, int blk, int row_off,
        int exp_rows = 0, int cw_stride = 0, int h_stride = 0) {
    constexpr int L           = AIT175V_L_BITS;
    constexpr int S           = 1 << (L - 3);
    constexpr uint32_t MASK   = AIT175V_MASK;
    constexpr uint32_t MASK_G = (uint32_t) (S - 1);
    constexpr uint32_t STRIDE = (uint32_t) (S / M_BEAM);
    constexpr int NC          = M_BEAM * T_PER_P;
    constexpr int BLOCK       = 256;
    static_assert(S % M_BEAM == 0, "M_BEAM must divide 131072");
    static_assert(T_PER_P == 4, "specialized for T_PER_P == 4");

    const int lr  = blockIdx.x;
    const int row = row_off + lr;
    if (row >= M) return;
    if (H_blk) H_blk += aitvl_exp_off(row, exp_rows, h_stride);
    if (col_w) col_w += aitvl_exp_off(row, exp_rows, cw_stride);
    const float d = d_row[row];
    if (d <= 0.0f) return;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n_blk = K / 256;
    const bool is_last_blk = (blk + 1 == n_blk);
    const size_t pay_b  = (size_t) n_blk * AIT175V_BLOCK_BYTES;
    const size_t slab_b = pay_b + AITVL_SLAB_ROWS * AIT175V_ROW_META_B;
    const int slab = row >> 4, r_in = row & 15;
    uint8_t  * W_slab = W_base + (size_t) slab * slab_b;
    uint8_t  * bp_cur = W_slab + (size_t) blk * AIT175V_BLOCK_BYTES;
    uint32_t * cw_cur = reinterpret_cast<uint32_t *>(bp_cur);
    uint32_t * fw_cur = reinterpret_cast<uint32_t *>(bp_cur + AIT175V_COARSE_BYTES);
    uint32_t * W_tail = reinterpret_cast<uint32_t *>(W_slab + pay_b);
    const uint32_t old_nxt0 = is_last_blk
        ? W_tail[r_in]
        : reinterpret_cast<const uint32_t *>(bp_cur + AIT175V_BLOCK_BYTES)[r_in];

    extern __shared__ uint8_t dyn_smem[];
    uint32_t * st_cur  = reinterpret_cast<uint32_t *>(dyn_smem);
    uint32_t * st_nxt  = st_cur + M_BEAM;
    float    * co_cur  = reinterpret_cast<float *>(st_nxt + M_BEAM);
    float    * co_nxt  = co_cur + M_BEAM;
    float    * cand_c  = co_nxt + M_BEAM;
    uint32_t * cand_st = reinterpret_cast<uint32_t *>(cand_c + NC);
    uint32_t * s_seen  = cand_st + NC;
    uint16_t * cand_p  = reinterpret_cast<uint16_t *>(s_seen + 4096);
    uint8_t  * cand_b  = reinterpret_cast<uint8_t *>(cand_p + NC);

    __shared__ uint8_t  s_sym_old[72], s_sym_new[72], s_fb_new[256];
    __shared__ float    s_mn[8], s_mx[8], thr_lo, thr_hi, s_base_c, s_inv_mean_d, s_J_old, s_J_new;
    __shared__ int      s_cnt, s_out, s_n_cur;
    __shared__ uint32_t s_new_tail;

    // Borrow s_seen[0..767] as s_u/s_y/s_r for J_old evaluation (zero extra SMEM).
    float * s_u = reinterpret_cast<float *>(s_seen);
    float * s_y = s_u + 256;
    float * s_r = s_y + 256;

    s_y[tid] = Y_blk[(size_t) row * 256u + (size_t) tid];
    const float hdiag_t = fmaxf(0.0f, H_blk[(size_t) tid * 256u + (size_t) tid]);
    float dsum = hdiag_t;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) dsum += __shfl_xor_sync(0xFFFFFFFFu, dsum, off);
    if (lane == 0) s_mn[warp] = dsum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_mn[w];
        s_inv_mean_d = (tot > 0.0f) ? (256.0f / tot) : 0.0f;
    }
    if (tid < 64) {
        const int bit = tid * 3, wi = bit >> 5, sh = bit & 31;
        const uint32_t lo = cw_cur[wi * AITVL_SLAB_ROWS + r_in];
        const uint32_t hi = (wi + 1 < 6) ? cw_cur[(wi + 1) * AITVL_SLAB_ROWS + r_in] : old_nxt0;
        const uint32_t st = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & MASK;
        s_sym_old[tid] = (uint8_t) (st & 7u);
    }
    if (tid < 7) s_sym_old[64 + tid] = (uint8_t) ((old_nxt0 >> (tid * 3)) & 7u);
    __syncthreads();
    if (tid < 64) {
        uint32_t st = 0u;
        #pragma unroll
        for (int k = 0; k < 7; ++k) st |= ((uint32_t) s_sym_old[tid + k] << (3 * k));
        const uint32_t c4 = dev_ait175_q4(st & MASK);
        const uint32_t f4 = (fw_cur[(tid >> 3) * AITVL_SLAB_ROWS + r_in] >> (tid & 7)) & 0x01010101u;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int ci = (int) ((c4 >> (8 * l)) & 0xFFu);
            const int fi = (int) ((f4 >> (8 * l)) & 1u);
            s_u[4 * tid + l] = (float) (ci + fi * (int) AIT175V_DELTA) - AIT175V_CENTRE;
        }
    }
    __syncthreads();
    const float j_old = aitvl_blk256_quad_err(H_blk, s_u, s_y, d, s_r, s_mn, tid);
    if (tid == 0) s_J_old = j_old;

    // Now clear s_seen and run the 64-step shifted-target beam.
    for (int i = tid; i < 4096; i += BLOCK) s_seen[i] = 0u;
    const float inv_mean_d = s_inv_mean_d;
    const float hd = 0.5f * (float) AIT175V_DELTA * d;
    const float * Y_row = Y_blk + (size_t) row * 256u;
    const float * cw_blk = col_w ? (col_w + (size_t) blk * 256u) : nullptr;
    uint16_t * bp_p = bp_p_buf + (size_t) lr * 64u * (size_t) M_BEAM;
    uint8_t  * bp_s = bp_s_buf + (size_t) lr * 64u * (size_t) M_BEAM;

    if (is_last_blk) {
        for (int i = tid; i < M_BEAM; i += BLOCK) {
            st_cur[i] = ((uint32_t) i * STRIDE) & MASK_G;
            co_cur[i] = 0.0f;
        }
        if (tid == 0) { s_n_cur = M_BEAM; s_base_c = 0.0f; }
    } else {
        if (tid == 0) {
            st_cur[0] = old_nxt0 & MASK_G;
            co_cur[0] = 0.0f;
            s_n_cur   = 1;
            s_base_c  = 0.0f;
        }
    }
    __syncthreads();

    for (int t = 0; t < 64; ++t) {
        const int ls = 63 - t;
        const bool is_forced = (ls < 6);
        const int n_cur = s_n_cur;
        const int n_cand = is_forced ? n_cur : (n_cur * T_PER_P);
        const float y0 = Y_row[ls * 4 + 0], y1 = Y_row[ls * 4 + 1], y2 = Y_row[ls * 4 + 2], y3 = Y_row[ls * 4 + 3];
        const float w0 = (inv_mean_d > 0.0f) ? (fmaxf(0.0f, H_blk[(size_t) (ls * 4 + 0) * 256u + (ls * 4 + 0)]) * inv_mean_d) : (cw_blk ? cw_blk[ls * 4 + 0] : 1.0f);
        const float w1 = (inv_mean_d > 0.0f) ? (fmaxf(0.0f, H_blk[(size_t) (ls * 4 + 1) * 256u + (ls * 4 + 1)]) * inv_mean_d) : (cw_blk ? cw_blk[ls * 4 + 1] : 1.0f);
        const float w2 = (inv_mean_d > 0.0f) ? (fmaxf(0.0f, H_blk[(size_t) (ls * 4 + 2) * 256u + (ls * 4 + 2)]) * inv_mean_d) : (cw_blk ? cw_blk[ls * 4 + 2] : 1.0f);
        const float w3 = (inv_mean_d > 0.0f) ? (fmaxf(0.0f, H_blk[(size_t) (ls * 4 + 3) * 256u + (ls * 4 + 3)]) * inv_mean_d) : (cw_blk ? cw_blk[ls * 4 + 3] : 1.0f);
        const float base_c = s_base_c;
        const uint32_t forced_sym = is_forced ? (uint32_t) s_sym_old[ls] : 0u;

        for (int p = tid; p < n_cur; p += BLOCK) {
            const uint32_t pg_sh = st_cur[p] << 3;
            const float pc = co_cur[p] - base_c;
            if (is_forced) {
                const uint32_t st = (pg_sh | forced_sym) & MASK;
                const uint32_t q4 = dev_ait175_q4(st);
                const float e0 = fabsf(y0 - ((float) ( q4        & 0xFFu) - AIT175V_COARSE_CTR) * d) - hd;
                const float e1 = fabsf(y1 - ((float) ((q4 >>  8) & 0xFFu) - AIT175V_COARSE_CTR) * d) - hd;
                const float e2 = fabsf(y2 - ((float) ((q4 >> 16) & 0xFFu) - AIT175V_COARSE_CTR) * d) - hd;
                const float e3 = fabsf(y3 - ((float) ((q4 >> 24) & 0xFFu) - AIT175V_COARSE_CTR) * d) - hd;
                cand_c[p]  = fmaf(w3 * e3, e3, fmaf(w2 * e2, e2, fmaf(w1 * e1, e1, fmaf(w0 * e0, e0, pc))));
                cand_st[p] = st & MASK_G;
                cand_p[p]  = (uint16_t) p;
                cand_b[p]  = (uint8_t) forced_sym;
            } else {
                float bc0 = 1e30f, bc1 = 1e30f, bc2 = 1e30f, bc3 = 1e30f;
                uint32_t bs0 = 0u, bs1 = 0u, bs2 = 0u, bs3 = 0u;
                uint8_t  by0 = 0u, by1 = 0u, by2 = 0u, by3 = 0u;
                #pragma unroll
                for (uint32_t sym = 0; sym < 8u; ++sym) {
                    const uint32_t st = (pg_sh | sym) & MASK;
                    const uint32_t q4 = dev_ait175_q4(st);
                    const float e0 = fabsf(y0 - ((float) ( q4        & 0xFFu) - AIT175V_COARSE_CTR) * d) - hd;
                    const float e1 = fabsf(y1 - ((float) ((q4 >>  8) & 0xFFu) - AIT175V_COARSE_CTR) * d) - hd;
                    const float e2 = fabsf(y2 - ((float) ((q4 >> 16) & 0xFFu) - AIT175V_COARSE_CTR) * d) - hd;
                    const float e3 = fabsf(y3 - ((float) ((q4 >> 24) & 0xFFu) - AIT175V_COARSE_CTR) * d) - hd;
                    const float c  = fmaf(w3 * e3, e3, fmaf(w2 * e2, e2, fmaf(w1 * e1, e1, fmaf(w0 * e0, e0, pc))));
                    const uint32_t stg = st & MASK_G;
                    ait2v_ins4(c, stg, (uint8_t) sym,
                               bc0, bc1, bc2, bc3, bs0, bs1, bs2, bs3, by0, by1, by2, by3);
                }
                const int idx0 = p * 4;
                cand_c[idx0 + 0] = bc0; cand_st[idx0 + 0] = bs0; cand_p[idx0 + 0] = (uint16_t) p; cand_b[idx0 + 0] = by0;
                cand_c[idx0 + 1] = bc1; cand_st[idx0 + 1] = bs1; cand_p[idx0 + 1] = (uint16_t) p; cand_b[idx0 + 1] = by1;
                cand_c[idx0 + 2] = bc2; cand_st[idx0 + 2] = bs2; cand_p[idx0 + 2] = (uint16_t) p; cand_b[idx0 + 2] = by2;
                cand_c[idx0 + 3] = bc3; cand_st[idx0 + 3] = bs3; cand_p[idx0 + 3] = (uint16_t) p; cand_b[idx0 + 3] = by3;
            }
        }
        __syncthreads();

        float lmn = 1e30f, lmx = -1e30f;
        for (int i = tid; i < n_cand; i += BLOCK) { const float v = cand_c[i]; lmn = fminf(lmn, v); lmx = fmaxf(lmx, v); }
        #pragma unroll
        for (int sh = 16; sh > 0; sh >>= 1) {
            lmn = fminf(lmn, __shfl_xor_sync(0xFFFFFFFFu, lmn, sh));
            lmx = fmaxf(lmx, __shfl_xor_sync(0xFFFFFFFFu, lmx, sh));
        }
        if (lane == 0) { s_mn[warp] = lmn; s_mx[warp] = lmx; }
        __syncthreads();
        if (tid == 0) {
            float mn = s_mn[0], mx = s_mx[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) { mn = fminf(mn, s_mn[w]); mx = fmaxf(mx, s_mx[w]); }
            thr_lo = mn; thr_hi = mx; s_base_c = mn;
        }
        __syncthreads();
        const float mn_all = s_base_c;
        const float mx_all = thr_hi;

        if (n_cand > M_BEAM) {
            for (int it = 0; it < ITERS_THR; ++it) {
                if (tid == 0) s_cnt = 0;
                __syncthreads();
                const float mid = 0.5f * (thr_lo + thr_hi);
                int lc = 0;
                for (int i = tid; i < n_cand; i += BLOCK) lc += (cand_c[i] <= mid);
                #pragma unroll
                for (int sh = 16; sh > 0; sh >>= 1) lc += __shfl_xor_sync(0xFFFFFFFFu, lc, sh);
                if (lane == 0 && lc) atomicAdd(&s_cnt, lc);
                __syncthreads();
                if (tid == 0) { if (s_cnt >= M_BEAM) thr_hi = mid; else thr_lo = mid; }
                __syncthreads();
            }
        }
        const float cut1 = (n_cand > M_BEAM) ? thr_hi : mx_all;
        if (tid == 0) s_out = 0;
        __syncthreads();

        for (int band = 0; band < 4; ++band) {
            const int cur_out = s_out;
            __syncthreads();
            if (cur_out >= M_BEAM) break;
            const float lo_b = mn_all + (cut1 - mn_all) * (0.25f * (float) band);
            const float hi_b = (band == 3) ? cut1 : (mn_all + (cut1 - mn_all) * (0.25f * (float) (band + 1)));
            for (int i = tid; i < n_cand; i += BLOCK) {
                const float cv = cand_c[i];
                const bool in_band = (band == 0) ? (cv <= hi_b) : ((cv > lo_b) && (cv <= hi_b));
                if (in_band) {
                    const uint32_t nst = cand_st[i];
                    const uint32_t mask = 1u << (nst & 31u);
                    if ((atomicOr(&s_seen[nst >> 5], mask) & mask) == 0u) {
                        const int pos = atomicAdd(&s_out, 1);
                        if (pos < M_BEAM) {
                            st_nxt[pos] = nst; co_nxt[pos] = cv;
                            bp_p[(size_t) t * (size_t) M_BEAM + (size_t) pos] = cand_p[i];
                            bp_s[(size_t) t * (size_t) M_BEAM + (size_t) pos] = cand_b[i];
                        }
                    }
                }
            }
            __syncthreads();
        }
        const int cur_out_after = s_out;
        __syncthreads();
        if (cur_out_after < M_BEAM && cut1 < mx_all) {
            const float mid_hi = 0.5f * (cut1 + mx_all);
            for (int band = 0; band < 2; ++band) {
                const int cur_out_hi = s_out;
                __syncthreads();
                if (cur_out_hi >= M_BEAM) break;
                const float lo_b = (band == 0) ? cut1 : mid_hi;
                const float hi_b = (band == 0) ? mid_hi : mx_all;
                for (int i = tid; i < n_cand; i += BLOCK) {
                    const float cv = cand_c[i];
                    if (cv > lo_b && cv <= hi_b) {
                        const uint32_t nst = cand_st[i];
                        const uint32_t mask = 1u << (nst & 31u);
                        if ((atomicOr(&s_seen[nst >> 5], mask) & mask) == 0u) {
                            const int pos = atomicAdd(&s_out, 1);
                            if (pos < M_BEAM) {
                                st_nxt[pos] = nst; co_nxt[pos] = cv;
                                bp_p[(size_t) t * (size_t) M_BEAM + (size_t) pos] = cand_p[i];
                                bp_s[(size_t) t * (size_t) M_BEAM + (size_t) pos] = cand_b[i];
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
        for (int i = tid; i < n_cand; i += BLOCK) s_seen[cand_st[i] >> 5] = 0u;
        const int n_next = min(s_out, M_BEAM);
        for (int i = tid; i < n_next; i += BLOCK) {
            st_cur[i] = st_nxt[i];
            co_cur[i] = co_nxt[i] - mn_all;
        }
        if (tid == 0) { s_n_cur = n_next; s_base_c = 0.0f; }
        __syncthreads();
    }

    if (tid == 0) {
        const int n_fin = s_n_cur;
        int best = 0; float bc = co_cur[0];
        for (int i = 1; i < n_fin; ++i) if (co_cur[i] < bc) { bc = co_cur[i]; best = i; }
        int cur = best;
        for (int t = 63; t >= 0; --t) {
            s_sym_new[63 - t] = bp_s[(size_t) t * (size_t) M_BEAM + (size_t) cur] & 7u;
            cur = (int) bp_p[(size_t) t * (size_t) M_BEAM + (size_t) cur];
        }
        if (is_last_blk) {
            const uint32_t nt = ((uint32_t) cur * STRIDE) & MASK_G;
            s_new_tail = nt;
            for (int k = 0; k < 7; ++k) s_sym_new[64 + k] = (uint8_t) ((nt >> (k * 3)) & 7u);
        } else {
            s_new_tail = old_nxt0;
            for (int k = 0; k < 7; ++k) s_sym_new[64 + k] = s_sym_old[64 + k];
        }
    }
    __syncthreads();

    // Beam is complete: safely borrow s_seen[0..767] again for s_u/s_y/s_r and verify H_blk error drops.
    s_y[tid] = Y_row[tid];
    if (tid < 64) {
        uint32_t st = 0u;
        #pragma unroll
        for (int k = 0; k < 7; ++k) st |= ((uint32_t) s_sym_new[tid + k] << (3 * k));
        const uint32_t c4 = dev_ait175_q4(st & MASK);
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int ci = (int) ((c4 >> (8 * l)) & 0xFFu);
            const float yv = Y_row[4 * tid + l];
            const int fi = (yv >= ((float) ci - AIT175V_COARSE_CTR) * d) ? 1 : 0;
            s_fb_new[4 * tid + l] = (uint8_t) fi;
            s_u[4 * tid + l] = (float) (ci + fi * (int) AIT175V_DELTA) - AIT175V_CENTRE;
        }
    }
    __syncthreads();
    const float j_new = aitvl_blk256_quad_err(H_blk, s_u, s_y, d, s_r, s_mn, tid);
    if (tid == 0) s_J_new = j_new;
    __syncthreads();

    if (s_J_new < s_J_old - 1e-11f * fmaxf(1.0f, fabsf(s_J_old))) {
        if (tid == 0) {
            uint32_t cw6[6] = { 0, 0, 0, 0, 0, 0 };
            for (int ls = 0; ls < 64; ++ls) {
                const uint32_t sym = s_sym_new[ls] & 7u;
                const int bit = ls * 3, wi = bit >> 5, sh = bit & 31;
                cw6[wi] |= sym << sh;
                if (sh > 29 && wi + 1 < 6) cw6[wi + 1] |= sym >> (32 - sh);
            }
            for (int w = 0; w < 6; ++w) cw_cur[w * AITVL_SLAB_ROWS + r_in] = cw6[w];
            if (is_last_blk) W_tail[r_in] = s_new_tail;
        }
        if (tid < 8) {
            uint32_t fww = 0u;
            for (int m = 0; m < 8; ++m) {
                const int s = tid * 8 + m;
                for (int l = 0; l < 4; ++l) fww |= ((uint32_t) s_fb_new[4 * s + l] << (8 * l + m));
            }
            fw_cur[tid * AITVL_SLAB_ROWS + r_in] = fww;
        }
    }
}

// 1) AIT2V block-256 H_b refinement (256 byte candidates in parallel, SMEM s_dq[16][256] -> 0 spills!)
// When y_stride > 0 and blk_in == -1, launches M * n_blk blocks in parallel (100% bit-exact: ls_min=3, byte-addressed).
__global__ void __launch_bounds__(256) k_ait2v_h_refine_blk(
        const float * __restrict__ Y_blk,   // [M, 256] or [M, K] when y_stride > 0
        const float * __restrict__ H_blk,   // [256, 256] or [n_blk, 256, 256] when y_stride > 0
        const float * __restrict__ d_row,   // [M]
        uint8_t     * __restrict__ w_out,
        int M, int K, int blk_in, int n_sweeps, int y_stride = 0, int early_exit = 1,
        int exp_rows = 0, int h_stride = 0) {
    const int n_blk = K / 256, n_steps = K / 4;
    const int row = (y_stride > 0) ? (blockIdx.x / n_blk) : blockIdx.x;
    const int blk = (y_stride > 0) ? (blockIdx.x % n_blk) : blk_in;
    if (row >= M || blk >= n_blk) return;
    const float d = d_row[row];
    if (d <= 0.0f) return;
    const float * H_cur = H_blk + aitvl_exp_off(row, exp_rows, h_stride) + ((y_stride > 0) ? ((size_t) blk * 256u * 256u) : 0u);
    const float * Y_cur = (y_stride > 0) ? (Y_blk + (size_t) row * (size_t) y_stride + (size_t) blk * 256u)
                                         : (Y_blk + (size_t) row * 256u);
    const int tid = threadIdx.x;
    const size_t pay_b = (size_t) 16 * n_steps, slab_b = pay_b + 96u;
    uint8_t  * slab_ptr = w_out + (size_t) (row >> 4) * slab_b;
    const int r_loc = row & 15;
    uint8_t  * wr_all = slab_ptr + (size_t) r_loc * n_steps;
    const uint32_t tail = reinterpret_cast<const uint32_t *>(slab_ptr + pay_b)[r_loc];

    __shared__ uint8_t s_sym[72]; // [0..63] = block bytes, [64..66] = right overlap bytes
    __shared__ float   s_u[256], s_y[256], s_g[256];
    __shared__ float   s_dq[16][256];
    __shared__ float   s_Hww[16][16];
    __shared__ float   s_wv[8], s_bv;
    __shared__ int     s_wi[8], s_bi;

    const int s0 = blk * 64;
    if (tid < 64) s_sym[tid] = wr_all[s0 + tid];
    if (tid < 3) {
        const int gs = s0 + 64 + tid;
        s_sym[64 + tid] = (gs < n_steps) ? wr_all[gs] : (uint8_t) ((tail >> (tid * 8)) & 0xFFu);
    }
    s_y[tid] = Y_cur[tid];
    __syncthreads();
    if (tid < 64) {
        const uint32_t st = (uint32_t) s_sym[tid] | ((uint32_t) s_sym[tid + 1] << 8)
                          | ((uint32_t) s_sym[tid + 2] << 16) | ((uint32_t) s_sym[tid + 3] << 24);
        const uint32_t q  = dev_ait2v_q4(st);
        #pragma unroll
        for (int j = 0; j < 4; ++j) s_u[tid * 4 + j] = (float) ((q >> (8 * j)) & 0xFFu) - AIT2V_CENTRE;
    }
    __syncthreads();

    const int ls_min = (blk > 0) ? 3 : 0;
    const int ls_max = (blk + 1 == n_blk) ? 64 : 64;
    for (int sw = 0; sw < n_sweeps; ++sw) {
        h_recompute_g(H_cur, s_u, s_y, d, s_g, 256, tid);
        int changed = 0;
        for (int ls = ls_min; ls < ls_max; ++ls) {
            const int st_lo = max(0, ls - 3);
            const int nw = (ls + 1 - st_lo) * 4;
            const int c_lo = st_lo * 4;
            const uint8_t old_b = s_sym[ls];
            const uint8_t cand  = (uint8_t) tid;
            const uint32_t b_p3 = (ls >= 3) ? s_sym[ls - 3] : 0u;
            const uint32_t b_p2 = (ls >= 2) ? s_sym[ls - 2] : 0u;
            const uint32_t b_p1 = (ls >= 1) ? s_sym[ls - 1] : 0u;
            const uint32_t b_n1 = s_sym[ls + 1];
            const uint32_t b_n2 = s_sym[ls + 2];
            const uint32_t b_n3 = s_sym[ls + 3];
            // Load H_ww[nw, nw] into SMEM.
            const int r = tid >> 4, c = tid & 15;
            if (r < nw && c < nw) s_Hww[r][c] = H_cur[(size_t) (c_lo + r) * 256 + (c_lo + c)];
            __syncthreads();

            int wi = 0;
            for (int ss = st_lo; ss <= ls; ++ss) {
                uint32_t st = 0u;
                if (ss == ls - 3)      st = b_p3 | (b_p2 << 8) | (b_p1 << 16) | ((uint32_t) cand << 24);
                else if (ss == ls - 2) st = b_p2 | (b_p1 << 8) | ((uint32_t) cand << 16) | (b_n1 << 24);
                else if (ss == ls - 1) st = b_p1 | ((uint32_t) cand << 8) | (b_n1 << 16) | (b_n2 << 24);
                else                   st = (uint32_t) cand | (b_n1 << 8) | (b_n2 << 16) | (b_n3 << 24);
                const uint32_t q = dev_ait2v_q4(st);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float un = (float) ((q >> (8 * j)) & 0xFFu) - AIT2V_CENTRE;
                    s_dq[wi][tid] = d * (un - s_u[c_lo + wi]);
                    ++wi;
                }
            }
            float dJ = 0.0f;
            if (cand != old_b) {
                float lin = 0.0f, quad = 0.0f;
                for (int i = 0; i < nw; ++i) {
                    const float di = s_dq[i][tid];
                    lin = fmaf(di, s_g[c_lo + i], lin);
                    float hs = 0.5f * s_Hww[i][i] * di;
                    for (int j = i + 1; j < nw; ++j) hs = fmaf(s_Hww[i][j], s_dq[j][tid], hs);
                    quad = fmaf(di, hs, quad);
                }
                dJ = 2.0f * (lin + quad);
            }
            block_argmin_256(dJ, (int) cand, s_wv, s_wi, &s_bv, &s_bi, tid);
            if (s_bi >= 0 && s_bv < -1e-11f) {
                const int win = s_bi;
                if (tid == 0) {
                    s_sym[ls] = (uint8_t) win;
                    for (int i = 0; i < nw; ++i) s_u[c_lo + i] += s_dq[i][win] / d;
                }
                __syncthreads();
                float dg = 0.0f;
                for (int i = 0; i < nw; ++i) dg = fmaf(s_dq[i][win], H_cur[(size_t) (c_lo + i) * 256 + tid], dg);
                s_g[tid] += dg;
                ++changed;
                __syncthreads();
            }
        }
        if (early_exit && changed == 0) break;
    }
    if (tid >= ls_min && tid < 64) wr_all[s0 + tid] = s_sym[tid];
}

// 2) AIT25V ring H_b refinement (R=256 or R=512, 32 candidates per 5-bit symbol, 0 spills!)
template <int RING_K>
__global__ void __launch_bounds__(256) k_ait25v_h_refine_blk(
        const float * __restrict__ Y_blk,
        const float * __restrict__ H_blk_arg,
        const float * __restrict__ d_seg,   // [M * n_seg]
        uint8_t     * __restrict__ w_out,
        int M, int K, int blk_in, int n_seg, int n_sweeps, int y_stride = 0, int early_exit = 1,
        int exp_rows = 0, int h_stride = 0) {
    constexpr int STEPS  = RING_K / 2;
    constexpr int WORDS  = (RING_K == 512) ? 40 : 20;
    constexpr int NBITS  = STEPS * 5;
    const int n_blk = K / RING_K;
    const int row = (y_stride > 0) ? (blockIdx.x / n_blk) : blockIdx.x;
    const int blk = (y_stride > 0) ? (blockIdx.x % n_blk) : blk_in;
    if (row >= M || blk >= n_blk) return;
    const float * H_blk = H_blk_arg + aitvl_exp_off(row, exp_rows, h_stride) + ((y_stride > 0) ? ((size_t) blk * (size_t) RING_K * (size_t) RING_K) : 0u);
    const float * Y_cur = (y_stride > 0) ? (Y_blk + (size_t) row * (size_t) y_stride + (size_t) blk * RING_K)
                                         : (Y_blk + (size_t) row * RING_K);
    const int seg = (blk * RING_K) / AIT25V_K_SEG;
    const float d = d_seg[(size_t) row * n_seg + seg];
    if (d <= 0.0f) return;
    const int tid = threadIdx.x;
    const size_t pay_b = (size_t) n_blk * WORDS * 64u, slab_b = pay_b + (size_t) 32u * n_seg;
    const int r_loc = row & 15;
    uint32_t * W_blk = reinterpret_cast<uint32_t *>(w_out + (size_t) (row >> 4) * slab_b) + (size_t) blk * WORDS * 16u;

    __shared__ uint8_t s_sym[STEPS];
    __shared__ float   s_u[RING_K], s_y[RING_K], s_g[RING_K];
    __shared__ float   s_dq[8][32];
    __shared__ float   s_Hww[8][8];
    __shared__ int     s_idx[8];
    __shared__ float   s_bv;
    __shared__ int     s_bi;

    for (int i = tid; i < RING_K; i += 256) s_y[i] = Y_cur[i];
    for (int st = tid; st < STEPS; st += 256) {
        const int start = (st * 5 - (AIT25V_L_BITS - 5) + NBITS) % NBITS;
        const int wi = start >> 5, sh = start & 31;
        const uint32_t lo = W_blk[wi * 16 + r_loc];
        const uint32_t hi = W_blk[((wi + 1 == WORDS) ? 0 : (wi + 1)) * 16 + r_loc];
        const uint32_t sL = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT25V_MASK;
        const uint32_t sr = dev_ait25_pair_q(sL);
        s_sym[st] = (uint8_t) ((sL >> (AIT25V_L_BITS - 5)) & 31u);
        s_u[2 * st + 0] = (float) ((int) (sr & 0xFFu) + (int) ((sr >> 8) & 0xFFu)) - AIT25V_CENTRE;
        s_u[2 * st + 1] = (float) ((int) ((sr >> 16) & 0xFFu) + (int) (sr >> 24)) - AIT25V_CENTRE;
    }
    __syncthreads();

    for (int sw = 0; sw < n_sweeps; ++sw) {
        h_recompute_g(H_blk, s_u, s_y, d, s_g, RING_K, tid);
        int changed = 0;
        for (int pos = 0; pos < STEPS; ++pos) {
            if (tid < 8) {
                const int st = (pos + (tid >> 1)) % STEPS;
                s_idx[tid] = 2 * st + (tid & 1);
            }
            __syncthreads();
            if (tid < 64) {
                const int r = tid >> 3, c = tid & 7;
                s_Hww[r][c] = H_blk[(size_t) s_idx[r] * RING_K + s_idx[c]];
            }
            __syncthreads();

            float dJ = 0.0f;
            if (tid < 32) {
                const uint8_t old_sy = s_sym[pos];
                const uint8_t cand = (uint8_t) tid;
                const uint32_t p3 = s_sym[(pos + STEPS - 3) % STEPS];
                const uint32_t p2 = s_sym[(pos + STEPS - 2) % STEPS];
                const uint32_t p1 = s_sym[(pos + STEPS - 1) % STEPS];
                const uint32_t n1 = s_sym[(pos + 1) % STEPS];
                const uint32_t n2 = s_sym[(pos + 2) % STEPS];
                const uint32_t n3 = s_sym[(pos + 3) % STEPS];
                const uint32_t c_u = (uint32_t) cand;
                // Exact 16-bit ring state at step pos+k: bit0=(sym[-3]>>4), bits1..5=sym[-2], bits6..10=sym[-1], bits11..15=sym[0].
                const uint32_t st0 = ((p3 >> 4)  | (p2 << 1) | (p1 << 6) | (c_u << 11)) & AIT25V_MASK;
                const uint32_t st1 = ((p2 >> 4)  | (p1 << 1) | (c_u << 6) | (n1 << 11)) & AIT25V_MASK;
                const uint32_t st2 = ((p1 >> 4)  | (c_u << 1) | (n1 << 6) | (n2 << 11)) & AIT25V_MASK;
                const uint32_t st3 = ((c_u >> 4) | (n1 << 1) | (n2 << 6) | (n3 << 11)) & AIT25V_MASK;
                const uint32_t sts[4] = { st0, st1, st2, st3 };
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t sr = dev_ait25_pair_q(sts[k]);
                    const float u0 = (float) ((int) (sr & 0xFFu) + (int) ((sr >> 8) & 0xFFu)) - AIT25V_CENTRE;
                    const float u1 = (float) ((int) ((sr >> 16) & 0xFFu) + (int) (sr >> 24)) - AIT25V_CENTRE;
                    s_dq[2 * k + 0][tid] = d * (u0 - s_u[s_idx[2 * k + 0]]);
                    s_dq[2 * k + 1][tid] = d * (u1 - s_u[s_idx[2 * k + 1]]);
                }
                if (cand != old_sy) {
                    float lin = 0.0f, quad = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float di = s_dq[i][tid];
                        lin = fmaf(di, s_g[s_idx[i]], lin);
                        float hs = 0.5f * s_Hww[i][i] * di;
                        for (int j = i + 1; j < 8; ++j) hs = fmaf(s_Hww[i][j], s_dq[j][tid], hs);
                        quad = fmaf(di, hs, quad);
                    }
                    dJ = 2.0f * (lin + quad);
                }
                // Warp-0 argmin across 32 candidates.
                int best_i = tid; float best_v = dJ;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
                    const int   oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
                    if (ov < best_v) { best_v = ov; best_i = oi; }
                }
                if (tid == 0) { s_bv = best_v; s_bi = best_i; }
            }
            __syncthreads();
            if (s_bv < -1e-11f) {
                const int win = s_bi;
                if (tid == 0) {
                    s_sym[pos] = (uint8_t) win;
                    for (int i = 0; i < 8; ++i) s_u[s_idx[i]] += s_dq[i][win] / d;
                }
                __syncthreads();
                for (int c = tid; c < RING_K; c += 256) {
                    float dg = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) dg = fmaf(s_dq[i][win], H_blk[(size_t) s_idx[i] * RING_K + c], dg);
                    s_g[c] += dg;
                }
                ++changed;
                __syncthreads();
            }
        }
        if (early_exit && changed == 0) break;
    }
    if (tid == 0) {
        uint32_t w40[40];
        for (int i = 0; i < WORDS; ++i) w40[i] = 0u;
        for (int t = 0; t < STEPS; ++t) {
            const uint32_t sym = s_sym[t] & 31u;
            const int bit = t * 5, wi = bit >> 5, sh = bit & 31;
            w40[wi] |= sym << sh;
            if (sh > 27) w40[(wi + 1 == WORDS) ? 0 : (wi + 1)] |= sym >> (32 - sh);
        }
        for (int w = 0; w < WORDS; ++w) W_blk[w * 16 + r_loc] = w40[w];
    }
}

// 3) AIT3V ring H_b refinement (R=256 or R=512): exact coarse-byte refinement + exact 1-bit fine-flip CD!
template <int RING_K>
__global__ void __launch_bounds__(256) k_ait3v_h_refine_blk(
        const float * __restrict__ Y_blk,
        const float * __restrict__ H_blk_arg,
        const float * __restrict__ d_row,
        uint8_t     * __restrict__ w_out,
        int M, int K, int blk_in, int n_sweeps, int y_stride = 0, int early_exit = 1,
        int exp_rows = 0, int h_stride = 0) {
    constexpr int N_STEPS  = RING_K / 4;
    constexpr int MASK_S   = N_STEPS - 1;
    constexpr int CW_WORDS = RING_K / 16;
    constexpr int FW_WORDS = RING_K / 32;
    constexpr int CW_BYTES = 16 * CW_WORDS * 4;
    constexpr int BLK_B    = (RING_K / 256) * 1536;

    const int n_blk = K / RING_K;
    const int row = (y_stride > 0) ? (blockIdx.x / n_blk) : blockIdx.x;
    const int blk = (y_stride > 0) ? (blockIdx.x % n_blk) : blk_in;
    if (row >= M || blk >= n_blk) return;
    const float d = d_row[row];
    if (d <= 0.0f) return;
    const float * H_blk = H_blk_arg + aitvl_exp_off(row, exp_rows, h_stride) + ((y_stride > 0) ? ((size_t) blk * (size_t) RING_K * (size_t) RING_K) : 0u);
    const float * Y_cur = (y_stride > 0) ? (Y_blk + (size_t) row * (size_t) y_stride + (size_t) blk * RING_K)
                                         : (Y_blk + (size_t) row * RING_K);
    const int tid = threadIdx.x;
    const size_t pay_b = (size_t) n_blk * BLK_B, slab_b = pay_b + 32u;
    const int r_loc = row & 15;
    uint8_t  * bp_blk = w_out + (size_t) (row >> 4) * slab_b + (size_t) blk * BLK_B;
    uint8_t  * sb     = bp_blk + (size_t) r_loc * CW_WORDS * 4u;
    uint32_t * fw     = reinterpret_cast<uint32_t *>(bp_blk + CW_BYTES) + (size_t) r_loc * FW_WORDS;

    __shared__ uint8_t s_sym[N_STEPS];
    __shared__ uint8_t s_fb[RING_K];
    __shared__ float   s_u[RING_K], s_y[RING_K], s_g[RING_K];
    __shared__ float   s_dq[16][256];
    __shared__ float   s_Hww[16][16];
    __shared__ int     s_idx[16];
    __shared__ float   s_wv[8], s_bv, s_cdq;
    __shared__ int     s_wi[8], s_bi, s_cc;

    for (int i = tid; i < RING_K; i += 256) s_y[i] = Y_cur[i];
    if (tid < N_STEPS) s_sym[tid] = sb[tid];
    __syncthreads();
    if (tid < N_STEPS) {
        const int s = tid;
        const uint32_t st = ((uint32_t) s_sym[(s - 3) & MASK_S] << 24)
                          | ((uint32_t) s_sym[(s - 2) & MASK_S] << 16)
                          | ((uint32_t) s_sym[(s - 1) & MASK_S] << 8)
                          |  (uint32_t) s_sym[s];
        const uint32_t c4 = dev_ait3v_coarse(st, s & 3);
        const uint32_t f4 = (fw[s >> 3] >> (s & 7)) & 0x01010101u;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int c = (int) ((c4 >> (8 * l)) & 0xFFu);
            const int f = (int) ((f4 >> (8 * l)) & 1u);
            s_fb[4 * s + l] = (uint8_t) f;
            s_u[4 * s + l]  = (float) (AIT3V_SC * c + AIT3V_DELTA * f) - AIT3V_CENTRE;
        }
    }
    __syncthreads();

    for (int sw = 0; sw < n_sweeps; ++sw) {
        h_recompute_g(H_blk, s_u, s_y, d, s_g, RING_K, tid);
        // First polish fine bits (fast, exact, orthogonal to coarse ring!).
        h_refine_fine_bits<RING_K>(H_blk, s_y, d, (float) AIT3V_DELTA, s_u, s_fb, s_g,
                                   s_wv, s_wi, RING_K, RING_K / 2, tid, &s_cc, &s_cdq);
        // Then sweep coarse symbols keeping each weight's current fine bit fixed.
        int changed = 0;
        for (int pos = 0; pos < N_STEPS; ++pos) {
            if (tid < 16) s_idx[tid] = 4 * ((pos + (tid >> 2)) & MASK_S) + (tid & 3);
            __syncthreads();
            const int r = tid >> 4, c = tid & 15;
            s_Hww[r][c] = H_blk[(size_t) s_idx[r] * RING_K + s_idx[c]];
            __syncthreads();

            const uint8_t old_sy = s_sym[pos];
            const uint8_t cand   = (uint8_t) tid;
            const uint32_t p3 = s_sym[(pos - 3) & MASK_S];
            const uint32_t p2 = s_sym[(pos - 2) & MASK_S];
            const uint32_t p1 = s_sym[(pos - 1) & MASK_S];
            const uint32_t n1 = s_sym[(pos + 1) & MASK_S];
            const uint32_t n2 = s_sym[(pos + 2) & MASK_S];
            const uint32_t n3 = s_sym[(pos + 3) & MASK_S];
            const uint32_t cu = (uint32_t) cand;
            const uint32_t sts[4] = {
                (p3 << 24) | (p2 << 16) | (p1 << 8) | cu,
                (p2 << 24) | (p1 << 16) | (cu << 8) | n1,
                (p1 << 24) | (cu << 16) | (n1 << 8) | n2,
                (cu << 24) | (n1 << 16) | (n2 << 8) | n3
            };
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int ss = (pos + k) & MASK_S;
                const uint32_t c4 = dev_ait3v_coarse(sts[k], ss & 3);
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const int wi = 4 * k + l;
                    const int ci = (int) ((c4 >> (8 * l)) & 0xFFu);
                    const float un = (float) (AIT3V_SC * ci + AIT3V_DELTA * (int) s_fb[s_idx[wi]]) - AIT3V_CENTRE;
                    s_dq[wi][tid] = d * (un - s_u[s_idx[wi]]);
                }
            }
            float dJ = 0.0f;
            if (cand != old_sy) {
                float lin = 0.0f, quad = 0.0f;
                for (int i = 0; i < 16; ++i) {
                    const float di = s_dq[i][tid];
                    lin = fmaf(di, s_g[s_idx[i]], lin);
                    float hs = 0.5f * s_Hww[i][i] * di;
                    for (int j = i + 1; j < 16; ++j) hs = fmaf(s_Hww[i][j], s_dq[j][tid], hs);
                    quad = fmaf(di, hs, quad);
                }
                dJ = 2.0f * (lin + quad);
            }
            block_argmin_256(dJ, (int) cand, s_wv, s_wi, &s_bv, &s_bi, tid);
            if (s_bi >= 0 && s_bv < -1e-11f) {
                const int win = s_bi;
                if (tid == 0) {
                    s_sym[pos] = (uint8_t) win;
                    for (int i = 0; i < 16; ++i) s_u[s_idx[i]] += s_dq[i][win] / d;
                }
                __syncthreads();
                for (int col = tid; col < RING_K; col += 256) {
                    float dg = 0.0f;
                    for (int i = 0; i < 16; ++i) dg = fmaf(s_dq[i][win], H_blk[(size_t) s_idx[i] * RING_K + col], dg);
                    s_g[col] += dg;
                }
                ++changed;
                __syncthreads();
            }
        }
        // Final fine-bit polish at end of sweep.
        h_refine_fine_bits<RING_K>(H_blk, s_y, d, (float) AIT3V_DELTA, s_u, s_fb, s_g,
                                   s_wv, s_wi, RING_K, RING_K / 2, tid, &s_cc, &s_cdq);
        if (early_exit && changed == 0) break;
    }

    if (tid < N_STEPS) sb[tid] = s_sym[tid];
    if (tid < FW_WORDS) {
        const int grp = tid;
        uint32_t fww = 0u;
        for (int m = 0; m < 8; ++m) {
            const int s = grp * 8 + m;
            for (int l = 0; l < 4; ++l) fww |= ((uint32_t) s_fb[4 * s + l] << (8 * l + m));
        }
        fw[grp] = fww;
    }
}

// 4) AIT35V ring H_b refinement (R=256 or R=512, 128 candidates per 7-bit symbol, 0 spills!)
template <int RING_K>
__global__ void __launch_bounds__(256) k_ait35v_h_refine_blk(
        const float * __restrict__ Y_blk,
        const float * __restrict__ H_blk_arg,
        const float * __restrict__ d_row,
        uint8_t     * __restrict__ w_out,
        int M, int K, int blk_in, int n_sweeps, int y_stride = 0, int early_exit = 1,
        int exp_rows = 0, int h_stride = 0) {
    constexpr int N_PAIRS   = RING_K / 2;
    constexpr int ROW_WORDS = (RING_K == 512) ? 56 : 28;
    constexpr int ROW_BYTES = ROW_WORDS * 4;
    constexpr int BLK_B     = 16 * ROW_BYTES;
    const int n_blk = K / RING_K;
    const int row = (y_stride > 0) ? (blockIdx.x / n_blk) : blockIdx.x;
    const int blk = (y_stride > 0) ? (blockIdx.x % n_blk) : blk_in;
    if (row >= M || blk >= n_blk) return;
    const float d = d_row[row];
    if (d <= 0.0f) return;
    const float * H_blk = H_blk_arg + aitvl_exp_off(row, exp_rows, h_stride) + ((y_stride > 0) ? ((size_t) blk * (size_t) RING_K * (size_t) RING_K) : 0u);
    const float * Y_cur = (y_stride > 0) ? (Y_blk + (size_t) row * (size_t) y_stride + (size_t) blk * RING_K)
                                         : (Y_blk + (size_t) row * RING_K);
    const int tid = threadIdx.x;
    const size_t pay_b = (size_t) n_blk * BLK_B, slab_b = pay_b + 64u;
    uint32_t * rw = reinterpret_cast<uint32_t *>(w_out + (size_t) (row >> 4) * slab_b + (size_t) blk * BLK_B + (size_t) (row & 15) * ROW_BYTES);

    __shared__ uint8_t s_sym[N_PAIRS];
    __shared__ float   s_u[RING_K], s_y[RING_K], s_g[RING_K];
    __shared__ float   s_dq[6][128];
    __shared__ float   s_Hww[6][6];
    __shared__ int     s_idx[6];
    __shared__ float   s_wv[8], s_bv;
    __shared__ int     s_wi[8], s_bi;

    for (int i = tid; i < RING_K; i += 256) s_y[i] = Y_cur[i];
    for (int p = tid; p < N_PAIRS; p += 256) {
        const int bit = p * 7, wi = bit >> 5, sh = bit & 31;
        const uint32_t lo = rw[wi], hi = rw[(wi + 1 == ROW_WORDS) ? 0 : (wi + 1)];
        const uint32_t s = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT35V_MASK;
        s_sym[p] = (uint8_t) (s & 127u);
        int q0, q1; dev_ait35_pair_q(s, ((N_PAIRS - 1) - p) & 3, q0, q1);
        s_u[2 * p + 0] = (float) q0 - AIT35V_CENTRE;
        s_u[2 * p + 1] = (float) q1 - AIT35V_CENTRE;
    }
    __syncthreads();

    for (int sw = 0; sw < n_sweeps; ++sw) {
        h_recompute_g(H_blk, s_u, s_y, d, s_g, RING_K, tid);
        int changed = 0;
        for (int pos = 0; pos < N_PAIRS; ++pos) {
            if (tid < 6) {
                const int p = (pos + N_PAIRS - (tid >> 1)) % N_PAIRS;
                s_idx[tid] = 2 * p + (tid & 1);
            }
            __syncthreads();
            if (tid < 36) {
                const int r = tid / 6, c = tid - r * 6;
                s_Hww[r][c] = H_blk[(size_t) s_idx[r] * RING_K + s_idx[c]];
            }
            __syncthreads();

            float dJ = 0.0f;
            int cand = -1;
            if (tid < 128) {
                const int old_sy = s_sym[pos];
                cand = tid;
                const uint32_t s_p2 = s_sym[(pos + N_PAIRS - 2) % N_PAIRS];
                const uint32_t s_p1 = s_sym[(pos + N_PAIRS - 1) % N_PAIRS];
                const uint32_t s_n1 = s_sym[(pos + 1) % N_PAIRS];
                const uint32_t s_n2 = s_sym[(pos + 2) % N_PAIRS];
                const uint32_t cu = (uint32_t) cand;
                // Window for changing sym[pos]: pairs pos, pos-1, pos-2 (18-bit state spans 3 symbols: p, p+1, p+2!).
                const uint32_t st0 = (cu | (s_n1 << 7) | (s_n2 << 14)) & AIT35V_MASK;
                const uint32_t st1 = (s_p1 | (cu << 7) | (s_n1 << 14)) & AIT35V_MASK;
                const uint32_t st2 = (s_p2 | (s_p1 << 7) | (cu << 14)) & AIT35V_MASK;
                const uint32_t sts[3] = { st0, st1, st2 };
                #pragma unroll
                for (int k = 0; k < 3; ++k) {
                    const int pk = (pos + N_PAIRS - k) % N_PAIRS;
                    int q0, q1; dev_ait35_pair_q(sts[k], ((N_PAIRS - 1) - pk) & 3, q0, q1);
                    s_dq[2 * k + 0][tid] = d * (((float) q0 - AIT35V_CENTRE) - s_u[s_idx[2 * k + 0]]);
                    s_dq[2 * k + 1][tid] = d * (((float) q1 - AIT35V_CENTRE) - s_u[s_idx[2 * k + 1]]);
                }
                if (cand != old_sy) {
                    float lin = 0.0f, quad = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 6; ++i) {
                        const float di = s_dq[i][tid];
                        lin = fmaf(di, s_g[s_idx[i]], lin);
                        float hs = 0.5f * s_Hww[i][i] * di;
                        for (int j = i + 1; j < 6; ++j) hs = fmaf(s_Hww[i][j], s_dq[j][tid], hs);
                        quad = fmaf(di, hs, quad);
                    }
                    dJ = 2.0f * (lin + quad);
                }
            }
            block_argmin_256(dJ, cand, s_wv, s_wi, &s_bv, &s_bi, tid);
            if (s_bi >= 0 && s_bv < -1e-11f) {
                const int win = s_bi;
                if (tid == 0) {
                    s_sym[pos] = (uint8_t) win;
                    for (int i = 0; i < 6; ++i) s_u[s_idx[i]] += s_dq[i][win] / d;
                }
                __syncthreads();
                for (int col = tid; col < RING_K; col += 256) {
                    float dg = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 6; ++i) dg = fmaf(s_dq[i][win], H_blk[(size_t) s_idx[i] * RING_K + col], dg);
                    s_g[col] += dg;
                }
                ++changed;
                __syncthreads();
            }
        }
        if (early_exit && changed == 0) break;
    }
    if (tid == 0) {
        for (int i = 0; i < ROW_WORDS; ++i) rw[i] = 0u;
        for (int p = 0; p < N_PAIRS; ++p) {
            const uint32_t sym = s_sym[p];
            const int bit = p * 7, wi = bit >> 5, sh = bit & 31;
            rw[wi] |= sym << sh;
            if (sh > 25) rw[(wi + 1 == ROW_WORDS) ? 0 : (wi + 1)] |= sym >> (32 - sh);
        }
    }
}

// 4d) AIT25V2 ring H_b refinement (R=256 or R=512, 32 candidates per 5-bit symbol, 8 affected weights, SOA-16, FP32 scale)
template <int RING_K>
__global__ void __launch_bounds__(256) k_ait25v2_h_refine_blk(
        const float * __restrict__ Y_blk,
        const float * __restrict__ H_blk_arg,
        const float * __restrict__ d_row,
        uint8_t     * __restrict__ w_out,
        int M, int K, int blk_in, int n_sweeps, int y_stride = 0, int early_exit = 1,
        int exp_rows = 0, int h_stride = 0) {
    constexpr int N_PAIRS   = RING_K / 2;
    constexpr int ROW_WORDS = (RING_K == 512) ? 40 : 20;
    constexpr int BLK_B     = 16 * ROW_WORDS * 4;
    const int n_blk = K / RING_K;
    const int row = (y_stride > 0) ? (blockIdx.x / n_blk) : blockIdx.x;
    const int blk = (y_stride > 0) ? (blockIdx.x % n_blk) : blk_in;
    if (row >= M || blk >= n_blk) return;
    const float d = d_row[row];
    if (d <= 0.0f) return;
    const float * H_blk = H_blk_arg + aitvl_exp_off(row, exp_rows, h_stride) + ((y_stride > 0) ? ((size_t) blk * (size_t) RING_K * (size_t) RING_K) : 0u);
    const float * Y_cur = (y_stride > 0) ? (Y_blk + (size_t) row * (size_t) y_stride + (size_t) blk * RING_K)
                                         : (Y_blk + (size_t) row * RING_K);
    const int tid = threadIdx.x;
    const int r_loc = row & 15;
    const size_t pay_b = (size_t) n_blk * BLK_B, slab_b = pay_b + 64u;
    uint32_t * bw_soa = reinterpret_cast<uint32_t *>(w_out + (size_t) (row >> 4) * slab_b + (size_t) blk * BLK_B);

    __shared__ uint8_t s_sym[N_PAIRS];
    __shared__ float   s_u[RING_K], s_y[RING_K], s_g[RING_K];
    __shared__ float   s_dq_win[8];
    __shared__ int     s_idx[8];
    __shared__ int     s_bi;

    const float inv_d = 1.0f / d;
    for (int i = tid; i < RING_K; i += 256) s_y[i] = Y_cur[i];
    for (int p = tid; p < N_PAIRS; p += 256) {
        const int bit = p * 5, wi = bit >> 5, sh = bit & 31;
        const uint32_t lo = bw_soa[wi * 16 + r_loc];
        const uint32_t hi = bw_soa[((wi + 1 == ROW_WORDS) ? 0 : (wi + 1)) * 16 + r_loc];
        const uint32_t s = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT25V2_MASK;
        s_sym[p] = (uint8_t) (s & 31u);
        float q0, q1; dev_ih4_alt_q01(s * AIT25V2_K_MULT, q0, q1);
        s_u[2 * p + 0] = q0 - AIT25V2_CENTRE;
        s_u[2 * p + 1] = q1 - AIT25V2_CENTRE;
    }
    __syncthreads();

    for (int sw = 0; sw < n_sweeps; ++sw) {
        h_recompute_g(H_blk, s_u, s_y, d, s_g, RING_K, tid);
        int changed = 0;
        for (int pos = 0; pos < N_PAIRS; ++pos) {
            if (tid < 32) {
                int idx[8];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int p = pos - k; if (p < 0) p += N_PAIRS;
                    idx[2 * k + 0] = 2 * p;
                    idx[2 * k + 1] = 2 * p + 1;
                }
                const int old_sy = s_sym[pos];
                int p_p3 = pos - 3; if (p_p3 < 0) p_p3 += N_PAIRS;
                int p_p2 = pos - 2; if (p_p2 < 0) p_p2 += N_PAIRS;
                int p_p1 = pos - 1; if (p_p1 < 0) p_p1 += N_PAIRS;
                int p_n1 = pos + 1; if (p_n1 >= N_PAIRS) p_n1 -= N_PAIRS;
                int p_n2 = pos + 2; if (p_n2 >= N_PAIRS) p_n2 -= N_PAIRS;
                int p_n3 = pos + 3; if (p_n3 >= N_PAIRS) p_n3 -= N_PAIRS;
                const uint32_t s_p3 = s_sym[p_p3], s_p2 = s_sym[p_p2], s_p1 = s_sym[p_p1];
                const uint32_t s_n1 = s_sym[p_n1], s_n2 = s_sym[p_n2], s_n3 = s_sym[p_n3];
                const uint32_t cu = (uint32_t) tid;
                const uint32_t sts[4] = {
                    (cu   | (s_n1 << 5) | (s_n2 << 10) | (s_n3 << 15)) & AIT25V2_MASK,
                    (s_p1 | (cu   << 5) | (s_n1 << 10) | (s_n2 << 15)) & AIT25V2_MASK,
                    (s_p2 | (s_p1 << 5) | (cu   << 10) | (s_n1 << 15)) & AIT25V2_MASK,
                    (s_p3 | (s_p2 << 5) | (s_p1 << 10) | (cu   << 15)) & AIT25V2_MASK,
                };
                float dq[8];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float q0, q1; dev_ih4_alt_q01(sts[k] * AIT25V2_K_MULT, q0, q1);
                    dq[2 * k + 0] = d * ((q0 - AIT25V2_CENTRE) - s_u[idx[2 * k + 0]]);
                    dq[2 * k + 1] = d * ((q1 - AIT25V2_CENTRE) - s_u[idx[2 * k + 1]]);
                }
                float dJ = 0.0f;
                if (tid != old_sy) {
                    float lin = 0.0f, quad = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float di = dq[i];
                        lin = fmaf(di, s_g[idx[i]], lin);
                        const float * hi = H_blk + (size_t) idx[i] * RING_K;
                        float hs = 0.5f * hi[idx[i]] * di;
                        #pragma unroll
                        for (int j = i + 1; j < 8; ++j) hs = fmaf(hi[idx[j]], dq[j], hs);
                        quad = fmaf(di, hs, quad);
                    }
                    dJ = 2.0f * (lin + quad);
                }
                float bv = dJ; int bi = tid;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                    const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                    if (ov < bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (bv < -1e-11f) {
                    if (tid == bi) {
                        s_sym[pos] = (uint8_t) bi;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            s_dq_win[i] = dq[i];
                            s_idx[i] = idx[i];
                            s_u[idx[i]] += dq[i] * inv_d;
                        }
                        s_bi = bi;
                    }
                } else if (tid == 0) {
                    s_bi = -1;
                }
            }
            __syncthreads();
            if (s_bi >= 0) {
                for (int col = tid; col < RING_K; col += 256) {
                    float dg = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) dg = fmaf(s_dq_win[i], H_blk[(size_t) s_idx[i] * RING_K + col], dg);
                    s_g[col] += dg;
                }
                ++changed;
                __syncthreads();
            }
        }
        if (early_exit && changed == 0) break;
    }
    if (tid == 0) {
        uint32_t tmp_w[ROW_WORDS];
        for (int i = 0; i < ROW_WORDS; ++i) tmp_w[i] = 0u;
        for (int p = 0; p < N_PAIRS; ++p) {
            const uint32_t sym = s_sym[p];
            const int bit = p * 5, wi = bit >> 5, sh = bit & 31;
            tmp_w[wi] |= sym << sh;
            if (sh > 27) tmp_w[(wi + 1 == ROW_WORDS) ? 0 : (wi + 1)] |= sym >> (32 - sh);
        }
        for (int i = 0; i < ROW_WORDS; ++i) bw_soa[i * 16 + r_loc] = tmp_w[i];
    }
}

// 4b) AIT3V2 ring H_b refinement (R=256 or R=512, 64 candidates per 6-bit symbol, 8 affected weights, SOA-16)
template <int RING_K>
__global__ void __launch_bounds__(256) k_ait3v2_h_refine_blk(
        const float * __restrict__ Y_blk,
        const float * __restrict__ H_blk_arg,
        const float * __restrict__ d_row,
        uint8_t     * __restrict__ w_out,
        int M, int K, int blk_in, int n_sweeps, int y_stride = 0, int early_exit = 1,
        int exp_rows = 0, int h_stride = 0) {
    constexpr int N_PAIRS   = RING_K / 2;
    constexpr int ROW_WORDS = (RING_K == 512) ? 48 : 24;
    constexpr int BLK_B     = 16 * ROW_WORDS * 4;
    const int n_blk = K / RING_K;
    const int row = (y_stride > 0) ? (blockIdx.x / n_blk) : blockIdx.x;
    const int blk = (y_stride > 0) ? (blockIdx.x % n_blk) : blk_in;
    if (row >= M || blk >= n_blk) return;
    const float d = d_row[row];
    if (d <= 0.0f) return;
    const float * H_blk = H_blk_arg + aitvl_exp_off(row, exp_rows, h_stride) + ((y_stride > 0) ? ((size_t) blk * (size_t) RING_K * (size_t) RING_K) : 0u);
    const float * Y_cur = (y_stride > 0) ? (Y_blk + (size_t) row * (size_t) y_stride + (size_t) blk * RING_K)
                                         : (Y_blk + (size_t) row * RING_K);
    const int tid = threadIdx.x;
    const int r_loc = row & 15;
    const size_t pay_b = (size_t) n_blk * BLK_B, slab_b = pay_b + 32u;
    uint32_t * bw_soa = reinterpret_cast<uint32_t *>(w_out + (size_t) (row >> 4) * slab_b + (size_t) blk * BLK_B);

    __shared__ uint8_t s_sym[N_PAIRS];
    __shared__ float   s_u[RING_K], s_y[RING_K], s_g[RING_K];
    __shared__ float   s_dq[8][64];
    __shared__ float   s_Hww[8][8];
    __shared__ int     s_idx[8];
    __shared__ float   s_wv[8], s_bv;
    __shared__ int     s_wi[8], s_bi;

    for (int i = tid; i < RING_K; i += 256) s_y[i] = Y_cur[i];
    for (int p = tid; p < N_PAIRS; p += 256) {
        const int bit = p * 6, wi = bit >> 5, sh = bit & 31;
        const uint32_t lo = bw_soa[wi * 16 + r_loc];
        const uint32_t hi = bw_soa[((wi + 1 == ROW_WORDS) ? 0 : (wi + 1)) * 16 + r_loc];
        const uint32_t s = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT3V2_MASK;
        s_sym[p] = (uint8_t) (s & 63u);
        float q0, q1; dev_ih4_alt_q01(s * AIT3V2_K_MULT, q0, q1);
        s_u[2 * p + 0] = q0 - AIT3V2_CENTRE;
        s_u[2 * p + 1] = q1 - AIT3V2_CENTRE;
    }
    __syncthreads();

    for (int sw = 0; sw < n_sweeps; ++sw) {
        h_recompute_g(H_blk, s_u, s_y, d, s_g, RING_K, tid);
        int changed = 0;
        for (int pos = 0; pos < N_PAIRS; ++pos) {
            if (tid < 8) {
                const int p = (pos + N_PAIRS - (tid >> 1)) % N_PAIRS;
                s_idx[tid] = 2 * p + (tid & 1);
            }
            __syncthreads();
            if (tid < 64) {
                const int r = tid >> 3, c = tid & 7;
                s_Hww[r][c] = H_blk[(size_t) s_idx[r] * RING_K + s_idx[c]];
            }
            __syncthreads();
            float dJ = 0.0f; int cand = -1;
            if (tid < 64) {
                const int old_sy = s_sym[pos];
                cand = tid;
                const uint32_t s_p3 = s_sym[(pos + N_PAIRS - 3) % N_PAIRS];
                const uint32_t s_p2 = s_sym[(pos + N_PAIRS - 2) % N_PAIRS];
                const uint32_t s_p1 = s_sym[(pos + N_PAIRS - 1) % N_PAIRS];
                const uint32_t s_n1 = s_sym[(pos + 1) % N_PAIRS];
                const uint32_t s_n2 = s_sym[(pos + 2) % N_PAIRS];
                const uint32_t s_n3 = s_sym[(pos + 3) % N_PAIRS];
                const uint32_t cu = (uint32_t) cand;
                const uint32_t sts[4] = {
                    (cu   | (s_n1 << 6) | (s_n2 << 12) | (s_n3 << 18)) & AIT3V2_MASK,
                    (s_p1 | (cu   << 6) | (s_n1 << 12) | (s_n2 << 18)) & AIT3V2_MASK,
                    (s_p2 | (s_p1 << 6) | (cu   << 12) | (s_n1 << 18)) & AIT3V2_MASK,
                    (s_p3 | (s_p2 << 6) | (s_p1 << 12) | (cu   << 18)) & AIT3V2_MASK,
                };
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float q0, q1; dev_ih4_alt_q01(sts[k] * AIT3V2_K_MULT, q0, q1);
                    s_dq[2 * k + 0][tid] = d * ((q0 - AIT3V2_CENTRE) - s_u[s_idx[2 * k + 0]]);
                    s_dq[2 * k + 1][tid] = d * ((q1 - AIT3V2_CENTRE) - s_u[s_idx[2 * k + 1]]);
                }
                if (cand != old_sy) {
                    float lin = 0.0f, quad = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float di = s_dq[i][tid];
                        lin = fmaf(di, s_g[s_idx[i]], lin);
                        float hs = 0.5f * s_Hww[i][i] * di;
                        for (int j = i + 1; j < 8; ++j) hs = fmaf(s_Hww[i][j], s_dq[j][tid], hs);
                        quad = fmaf(di, hs, quad);
                    }
                    dJ = 2.0f * (lin + quad);
                }
            }
            block_argmin_256(dJ, cand, s_wv, s_wi, &s_bv, &s_bi, tid);
            if (s_bi >= 0 && s_bv < -1e-11f) {
                const int win = s_bi;
                if (tid == 0) {
                    s_sym[pos] = (uint8_t) win;
                    for (int i = 0; i < 8; ++i) s_u[s_idx[i]] += s_dq[i][win] / d;
                }
                __syncthreads();
                for (int col = tid; col < RING_K; col += 256) {
                    float dg = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) dg = fmaf(s_dq[i][win], H_blk[(size_t) s_idx[i] * RING_K + col], dg);
                    s_g[col] += dg;
                }
                ++changed;
                __syncthreads();
            }
        }
        if (early_exit && changed == 0) break;
    }
    if (tid == 0) {
        uint32_t tmp_w[ROW_WORDS];
        for (int i = 0; i < ROW_WORDS; ++i) tmp_w[i] = 0u;
        for (int p = 0; p < N_PAIRS; ++p) {
            const uint32_t sym = s_sym[p];
            const int bit = p * 6, wi = bit >> 5, sh = bit & 31;
            tmp_w[wi] |= sym << sh;
            if (sh > 26) tmp_w[(wi + 1 == ROW_WORDS) ? 0 : (wi + 1)] |= sym >> (32 - sh);
        }
        for (int i = 0; i < ROW_WORDS; ++i) bw_soa[i * 16 + r_loc] = tmp_w[i];
    }
}

// 4c) AIT35V2 ring H_b refinement (R=256 or R=512, 128 candidates per 7-bit symbol, 8 affected weights, SOA-16)
template <int RING_K>
__global__ void __launch_bounds__(256) k_ait35v2_h_refine_blk(
        const float * __restrict__ Y_blk,
        const float * __restrict__ H_blk_arg,
        const float * __restrict__ d_row,
        uint8_t     * __restrict__ w_out,
        int M, int K, int blk_in, int n_sweeps, int y_stride = 0, int early_exit = 1,
        int exp_rows = 0, int h_stride = 0) {
    constexpr int N_PAIRS   = RING_K / 2;
    constexpr int ROW_WORDS = (RING_K == 512) ? 56 : 28;
    constexpr int BLK_B     = 16 * ROW_WORDS * 4;
    const int n_blk = K / RING_K;
    const int row = (y_stride > 0) ? (blockIdx.x / n_blk) : blockIdx.x;
    const int blk = (y_stride > 0) ? (blockIdx.x % n_blk) : blk_in;
    if (row >= M || blk >= n_blk) return;
    const float d = d_row[row];
    if (d <= 0.0f) return;
    const float * H_blk = H_blk_arg + aitvl_exp_off(row, exp_rows, h_stride) + ((y_stride > 0) ? ((size_t) blk * (size_t) RING_K * (size_t) RING_K) : 0u);
    const float * Y_cur = (y_stride > 0) ? (Y_blk + (size_t) row * (size_t) y_stride + (size_t) blk * RING_K)
                                         : (Y_blk + (size_t) row * RING_K);
    const int tid = threadIdx.x;
    const int r_loc = row & 15;
    const size_t pay_b = (size_t) n_blk * BLK_B, slab_b = pay_b + 64u;
    uint32_t * bw_soa = reinterpret_cast<uint32_t *>(w_out + (size_t) (row >> 4) * slab_b + (size_t) blk * BLK_B);

    __shared__ uint8_t s_sym[N_PAIRS];
    __shared__ float   s_u[RING_K], s_y[RING_K], s_g[RING_K];
    __shared__ float   s_dq[8][128];
    __shared__ float   s_Hww[8][8];
    __shared__ int     s_idx[8];
    __shared__ float   s_wv[8], s_bv;
    __shared__ int     s_wi[8], s_bi;

    for (int i = tid; i < RING_K; i += 256) s_y[i] = Y_cur[i];
    for (int p = tid; p < N_PAIRS; p += 256) {
        const int bit = p * 7, wi = bit >> 5, sh = bit & 31;
        const uint32_t lo = bw_soa[wi * 16 + r_loc];
        const uint32_t hi = bw_soa[((wi + 1 == ROW_WORDS) ? 0 : (wi + 1)) * 16 + r_loc];
        const uint32_t s = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT35V2_MASK;
        s_sym[p] = (uint8_t) (s & 127u);
        float q0, q1; dev_ih4_alt_q01(s * AIT35V2_K_MULT, q0, q1);
        s_u[2 * p + 0] = q0 - AIT35V2_CENTRE;
        s_u[2 * p + 1] = q1 - AIT35V2_CENTRE;
    }
    __syncthreads();

    for (int sw = 0; sw < n_sweeps; ++sw) {
        h_recompute_g(H_blk, s_u, s_y, d, s_g, RING_K, tid);
        int changed = 0;
        for (int pos = 0; pos < N_PAIRS; ++pos) {
            if (tid < 8) {
                const int p = (pos + N_PAIRS - (tid >> 1)) % N_PAIRS;
                s_idx[tid] = 2 * p + (tid & 1);
            }
            __syncthreads();
            if (tid < 64) {
                const int r = tid >> 3, c = tid & 7;
                s_Hww[r][c] = H_blk[(size_t) s_idx[r] * RING_K + s_idx[c]];
            }
            __syncthreads();
            float dJ = 0.0f; int cand = -1;
            if (tid < 128) {
                const int old_sy = s_sym[pos];
                cand = tid;
                const uint32_t s_p3 = s_sym[(pos + N_PAIRS - 3) % N_PAIRS];
                const uint32_t s_p2 = s_sym[(pos + N_PAIRS - 2) % N_PAIRS];
                const uint32_t s_p1 = s_sym[(pos + N_PAIRS - 1) % N_PAIRS];
                const uint32_t s_n1 = s_sym[(pos + 1) % N_PAIRS];
                const uint32_t s_n2 = s_sym[(pos + 2) % N_PAIRS];
                const uint32_t s_n3 = s_sym[(pos + 3) % N_PAIRS];
                const uint32_t cu = (uint32_t) cand;
                const uint32_t sts[4] = {
                    (cu   | (s_n1 << 7) | (s_n2 << 14) | (s_n3 << 21)) & AIT35V2_MASK,
                    (s_p1 | (cu   << 7) | (s_n1 << 14) | (s_n2 << 21)) & AIT35V2_MASK,
                    (s_p2 | (s_p1 << 7) | (cu   << 14) | (s_n1 << 21)) & AIT35V2_MASK,
                    (s_p3 | (s_p2 << 7) | (s_p1 << 14) | (cu   << 21)) & AIT35V2_MASK,
                };
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float q0, q1; dev_ih4_alt_q01(sts[k] * AIT35V2_K_MULT, q0, q1);
                    s_dq[2 * k + 0][tid] = d * ((q0 - AIT35V2_CENTRE) - s_u[s_idx[2 * k + 0]]);
                    s_dq[2 * k + 1][tid] = d * ((q1 - AIT35V2_CENTRE) - s_u[s_idx[2 * k + 1]]);
                }
                if (cand != old_sy) {
                    float lin = 0.0f, quad = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float di = s_dq[i][tid];
                        lin = fmaf(di, s_g[s_idx[i]], lin);
                        float hs = 0.5f * s_Hww[i][i] * di;
                        for (int j = i + 1; j < 8; ++j) hs = fmaf(s_Hww[i][j], s_dq[j][tid], hs);
                        quad = fmaf(di, hs, quad);
                    }
                    dJ = 2.0f * (lin + quad);
                }
            }
            block_argmin_256(dJ, cand, s_wv, s_wi, &s_bv, &s_bi, tid);
            if (s_bi >= 0 && s_bv < -1e-11f) {
                const int win = s_bi;
                if (tid == 0) {
                    s_sym[pos] = (uint8_t) win;
                    for (int i = 0; i < 8; ++i) s_u[s_idx[i]] += s_dq[i][win] / d;
                }
                __syncthreads();
                for (int col = tid; col < RING_K; col += 256) {
                    float dg = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) dg = fmaf(s_dq[i][win], H_blk[(size_t) s_idx[i] * RING_K + col], dg);
                    s_g[col] += dg;
                }
                ++changed;
                __syncthreads();
            }
        }
        if (early_exit && changed == 0) break;
    }
    if (tid == 0) {
        uint32_t tmp_w[ROW_WORDS];
        for (int i = 0; i < ROW_WORDS; ++i) tmp_w[i] = 0u;
        for (int p = 0; p < N_PAIRS; ++p) {
            const uint32_t sym = s_sym[p];
            const int bit = p * 7, wi = bit >> 5, sh = bit & 31;
            tmp_w[wi] |= sym << sh;
            if (sh > 25) tmp_w[(wi + 1 == ROW_WORDS) ? 0 : (wi + 1)] |= sym >> (32 - sh);
        }
        for (int i = 0; i < ROW_WORDS; ++i) bw_soa[i * 16 + r_loc] = tmp_w[i];
    }
}

// 5) AIT1.75V block-256 H_b refinement: exact 1-bit fine-flip CD + coarse 3-bit symbol CD (0 spills!)
// When y_stride > 0: blk_in==-2 runs even blocks, blk_in==-3 runs odd blocks (race-free on cw[0] word boundary!).
__global__ void __launch_bounds__(256, 2) k_ait175v_h_refine_blk(
        const float * __restrict__ Y_blk,   // [M, 256] or [M, K] when y_stride > 0
        const float * __restrict__ H_blk_arg,
        const float * __restrict__ d_row,
        uint8_t     * __restrict__ w_out,
        int M, int K, int blk_in, int n_sweeps, int y_stride = 0, int early_exit = 1,
        int exp_rows = 0, int h_stride = 0) {
    const int n_blk = K / 256;
    int row = blockIdx.x;
    int blk = blk_in;
    if (y_stride > 0) {
        const int parity = (blk_in == -3) ? 1 : 0;
        const int n_wave = (n_blk + (parity == 0 ? 1 : 0)) / 2;
        if (n_wave <= 0) return;
        row = blockIdx.x / n_wave;
        blk = (blockIdx.x % n_wave) * 2 + parity;
    }
    if (row >= M || blk >= n_blk) return;
    const float d = d_row[row];
    if (d <= 0.0f) return;
    const float * H_blk = H_blk_arg + aitvl_exp_off(row, exp_rows, h_stride) + ((y_stride > 0) ? ((size_t) blk * 256u * 256u) : 0u);
    const float * Y_cur = (y_stride > 0) ? (Y_blk + (size_t) row * (size_t) y_stride + (size_t) blk * 256u)
                                         : (Y_blk + (size_t) row * 256u);
    const int tid = threadIdx.x;
    const size_t pay_b = (size_t) n_blk * AIT175V_BLOCK_BYTES, slab_b = pay_b + 96u;
    const int r_loc = row & 15;
    uint8_t  * slab_ptr = w_out + (size_t) (row >> 4) * slab_b;
    uint8_t  * bp_cur   = slab_ptr + (size_t) blk * AIT175V_BLOCK_BYTES;
    uint32_t * cw_cur   = reinterpret_cast<uint32_t *>(bp_cur);
    uint32_t * fw_cur   = reinterpret_cast<uint32_t *>(bp_cur + AIT175V_COARSE_BYTES);
    const uint32_t nxt0 = (blk + 1 < n_blk)
        ? reinterpret_cast<const uint32_t *>(bp_cur + AIT175V_BLOCK_BYTES)[r_loc]
        : reinterpret_cast<const uint32_t *>(slab_ptr + pay_b)[r_loc];

    __shared__ uint8_t s_sym[72]; // [0..63] = block 3-bit syms, [64..70] = right overlap
    __shared__ uint8_t s_fb[256];
    __shared__ float   s_u[256], s_y[256], s_g[256];
    __shared__ float   s_dq[28][8];
    __shared__ float   s_wv[8], s_bv, s_cdq;
    __shared__ int     s_wi[8], s_bi, s_cc;

    s_y[tid] = Y_cur[tid];
    if (tid < 64) {
        const int bit = tid * 3, wi = bit >> 5, sh = bit & 31;
        const uint32_t lo = cw_cur[wi * 16 + r_loc];
        const uint32_t hi = (wi + 1 < 6) ? cw_cur[(wi + 1) * 16 + r_loc] : nxt0;
        const uint32_t st = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT175V_MASK;
        s_sym[tid] = (uint8_t) (st & 7u);
    }
    if (tid < 7) {
        const int bit = tid * 3;
        s_sym[64 + tid] = (uint8_t) ((nxt0 >> bit) & 7u);
    }
    __syncthreads();
    if (tid < 64) {
        uint32_t st = 0u;
        #pragma unroll
        for (int k = 0; k < 7; ++k) st |= ((uint32_t) s_sym[tid + k] << (3 * k));
        st &= AIT175V_MASK;
        const uint32_t c4 = dev_ait175_q4(st);
        const uint32_t f4 = (fw_cur[(tid >> 3) * 16 + r_loc] >> (tid & 7)) & 0x01010101u;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int ci = (int) ((c4 >> (8 * l)) & 0xFFu);
            const int fi = (int) ((f4 >> (8 * l)) & 1u);
            s_fb[4 * tid + l] = (uint8_t) fi;
            s_u[4 * tid + l]  = (float) (ci + fi * (int) AIT175V_DELTA) - AIT175V_CENTRE;
        }
    }
    __syncthreads();

    const int ls_min = (blk > 0) ? 6 : 0;
    for (int sw = 0; sw < n_sweeps; ++sw) {
        h_recompute_g(H_blk, s_u, s_y, d, s_g, 256, tid);
        // Independent fine bits first — huge fast win on outlier directions!
        h_refine_fine_bits<256>(H_blk, s_y, d, (float) AIT175V_DELTA, s_u, s_fb, s_g,
                                s_wv, s_wi, 256, 128, tid, &s_cc, &s_cdq);
        // Coarse 3-bit symbols (8 candidates, window <= 7 steps = 28 weights inside block b).
        int changed = 0;
        for (int pos = ls_min; pos < 64; ++pos) {
            const int st_lo = max(0, pos - 6);
            const int n_st  = pos + 1 - st_lo;
            const int nw    = n_st * 4;
            const int c_lo  = st_lo * 4;
            if (tid < 8) {
                const uint8_t old_sy = s_sym[pos];
                int wi = 0;
                for (int ss = st_lo; ss <= pos; ++ss) {
                    uint32_t st = 0u;
                    #pragma unroll
                    for (int k = 0; k < 7; ++k) {
                        const uint32_t sy = (ss + k == pos) ? (uint32_t) tid : (uint32_t) s_sym[ss + k];
                        st |= (sy << (3 * k));
                    }
                    const uint32_t c4 = dev_ait175_q4(st & AIT175V_MASK);
                    #pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        const int ci = (int) ((c4 >> (8 * l)) & 0xFFu);
                        const float un = (float) (ci + (int) s_fb[c_lo + wi] * (int) AIT175V_DELTA) - AIT175V_CENTRE;
                        s_dq[wi][tid] = d * (un - s_u[c_lo + wi]);
                        ++wi;
                    }
                }
                float dJ = 0.0f;
                if (tid != (int) old_sy) {
                    float lin = 0.0f, quad = 0.0f;
                    for (int i = 0; i < nw; ++i) {
                        const float di = s_dq[i][tid];
                        lin = fmaf(di, s_g[c_lo + i], lin);
                        const float * Hi = H_blk + (size_t) (c_lo + i) * 256 + c_lo;
                        float hs = 0.5f * Hi[i] * di;
                        for (int j = i + 1; j < nw; ++j) hs = fmaf(Hi[j], s_dq[j][tid], hs);
                        quad = fmaf(di, hs, quad);
                    }
                    dJ = 2.0f * (lin + quad);
                }
                int bi = tid; float bv = dJ;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xFFu, bv, off);
                    const int   oi = __shfl_xor_sync(0xFFu, bi, off);
                    if (ov < bv) { bv = ov; bi = oi; }
                }
                if (tid == 0) { s_bv = bv; s_bi = bi; }
            }
            __syncthreads();
            if (s_bv < -1e-11f) {
                const int win = s_bi;
                if (tid == 0) {
                    s_sym[pos] = (uint8_t) win;
                    for (int i = 0; i < nw; ++i) s_u[c_lo + i] += s_dq[i][win] / d;
                }
                __syncthreads();
                float dg = 0.0f;
                for (int i = 0; i < nw; ++i) dg = fmaf(s_dq[i][win], H_blk[(size_t) (c_lo + i) * 256 + tid], dg);
                s_g[tid] += dg;
                ++changed;
                __syncthreads();
            }
        }
        h_refine_fine_bits<256>(H_blk, s_y, d, (float) AIT175V_DELTA, s_u, s_fb, s_g,
                                s_wv, s_wi, 256, 128, tid, &s_cc, &s_cdq);
        if (early_exit && changed == 0) break;
    }

    if (tid == 0) {
        uint32_t cw6[6] = { 0, 0, 0, 0, 0, 0 };
        for (int ls = 0; ls < 64; ++ls) {
            const uint32_t sym = s_sym[ls] & 7u;
            const int bit = ls * 3, wi = bit >> 5, sh = bit & 31;
            cw6[wi] |= sym << sh;
            if (sh > 29 && wi + 1 < 6) cw6[wi + 1] |= sym >> (32 - sh);
        }
        for (int w = 0; w < 6; ++w) cw_cur[w * 16 + r_loc] = cw6[w];
    }
    if (tid < 8) {
        uint32_t fww = 0u;
        for (int m = 0; m < 8; ++m) {
            const int s = tid * 8 + m;
            for (int l = 0; l < 4; ++l) fww |= ((uint32_t) s_fb[4 * s + l] << (8 * l + m));
        }
        fw_cur[tid * 16 + r_loc] = fww;
    }
}

// Decode one block [M, B] into Q_blk [M, B] (float, scaled by d_in) AND/OR unscaled u_blk = q - centre.
template <int FMT, int B>
__global__ void __launch_bounds__(256) k_aitvl_decode_blk(
        const uint8_t * __restrict__ w_out,
        const float   * __restrict__ d_in,     // [M] or [M * n_seg] for AIT25V
        float         * __restrict__ out_blk,  // [M, B]
        int M, int K, int blk, int n_seg, bool scaled) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int r_loc = row & 15, slab = row >> 4;
    float d = 1.0f;
    if (scaled) {
        d = (FMT == 2) ? d_in[(size_t) row * n_seg + (blk * B) / AIT25V_K_SEG] : d_in[row];
    }
    float * dst = out_blk + (size_t) row * B;
    if constexpr (FMT == 0) { // AIT175V, B = 256
        const int n_blk = K / 256;
        const size_t pay_b = (size_t) n_blk * AIT175V_BLOCK_BYTES, slab_b = pay_b + 96u;
        const uint8_t * sp = w_out + (size_t) slab * slab_b;
        const uint8_t * bp = sp + (size_t) blk * AIT175V_BLOCK_BYTES;
        const uint32_t * cw = reinterpret_cast<const uint32_t *>(bp);
        const uint32_t * fw = reinterpret_cast<const uint32_t *>(bp + AIT175V_COARSE_BYTES);
        const uint32_t nxt0 = (blk + 1 < n_blk)
            ? reinterpret_cast<const uint32_t *>(bp + AIT175V_BLOCK_BYTES)[r_loc]
            : reinterpret_cast<const uint32_t *>(sp + pay_b)[r_loc];
        if (tid < 64) {
            const int bit = tid * 3, wi = bit >> 5, sh = bit & 31;
            const uint32_t lo = cw[wi * 16 + r_loc];
            const uint32_t hi = (wi + 1 < 6) ? cw[(wi + 1) * 16 + r_loc] : nxt0;
            const uint32_t st = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT175V_MASK;
            const uint32_t c4 = dev_ait175_q4(st);
            const uint32_t f4 = (fw[(tid >> 3) * 16 + r_loc] >> (tid & 7)) & 0x01010101u;
            const uint32_t q4 = c4 + f4 * AIT175V_DELTA;
            for (int l = 0; l < 4; ++l) dst[tid * 4 + l] = ((float) ((q4 >> (8 * l)) & 0xFFu) - AIT175V_CENTRE) * d;
        }
    } else if constexpr (FMT == 1) { // AIT2V, B = 256
        const int n_steps = K / 4;
        const size_t pay_b = (size_t) 16 * n_steps, slab_b = pay_b + 96u;
        const uint8_t * sp = w_out + (size_t) slab * slab_b;
        const uint8_t * wr = sp + (size_t) r_loc * n_steps;
        const uint32_t tail = reinterpret_cast<const uint32_t *>(sp + pay_b)[r_loc];
        if (tid < 64) {
            const int s = blk * 64 + tid;
            const uint32_t b0 = wr[s];
            const uint32_t b1 = (s + 1 < n_steps) ? wr[s + 1] : ((tail >> ((s + 1 - n_steps) * 8)) & 0xFFu);
            const uint32_t b2 = (s + 2 < n_steps) ? wr[s + 2] : ((tail >> ((s + 2 - n_steps) * 8)) & 0xFFu);
            const uint32_t b3 = (s + 3 < n_steps) ? wr[s + 3] : ((tail >> ((s + 3 - n_steps) * 8)) & 0xFFu);
            const uint32_t q = dev_ait2v_q4(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
            for (int l = 0; l < 4; ++l) dst[tid * 4 + l] = ((float) ((q >> (8 * l)) & 0xFFu) - AIT2V_CENTRE) * d;
        }
    } else if constexpr (FMT == 2) { // AIT25V, B = 256/512
        constexpr int STEPS = B / 2, WORDS = (B == 512) ? 40 : 20, NBITS = STEPS * 5;
        const int n_blk = K / B;
        const size_t pay_b = (size_t) n_blk * WORDS * 64u, slab_b = pay_b + (size_t) 32u * n_seg;
        const uint32_t * wb = reinterpret_cast<const uint32_t *>(w_out + (size_t) slab * slab_b) + (size_t) blk * WORDS * 16u;
        for (int st = tid; st < STEPS; st += 256) {
            const int start = (st * 5 - (AIT25V_L_BITS - 5) + NBITS) % NBITS;
            const int wi = start >> 5, sh = start & 31;
            const uint32_t lo = wb[wi * 16 + r_loc];
            const uint32_t hi = wb[((wi + 1 == WORDS) ? 0 : (wi + 1)) * 16 + r_loc];
            const uint32_t sL = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT25V_MASK;
            const uint32_t sr = dev_ait25_pair_q(sL);
            dst[2 * st + 0] = ((float) ((int) (sr & 0xFFu) + (int) ((sr >> 8) & 0xFFu)) - AIT25V_CENTRE) * d;
            dst[2 * st + 1] = ((float) ((int) ((sr >> 16) & 0xFFu) + (int) (sr >> 24)) - AIT25V_CENTRE) * d;
        }
    } else if constexpr (FMT == 3) { // AIT3V, B = 256/512
        constexpr int N_STEPS = B / 4, MASK_S = N_STEPS - 1, CW_WORDS = B / 16, FW_WORDS = B / 32;
        constexpr int CW_BYTES = 16 * CW_WORDS * 4, BLK_B = (B / 256) * 1536;
        const int n_blk = K / B;
        const size_t pay_b = (size_t) n_blk * BLK_B, slab_b = pay_b + 32u;
        const uint8_t  * bp = w_out + (size_t) slab * slab_b + (size_t) blk * BLK_B;
        const uint8_t  * sb = bp + (size_t) r_loc * CW_WORDS * 4u;
        const uint32_t * fw = reinterpret_cast<const uint32_t *>(bp + CW_BYTES) + (size_t) r_loc * FW_WORDS;
        for (int s = tid; s < N_STEPS; s += 256) {
            const uint32_t st = ((uint32_t) sb[(s - 3) & MASK_S] << 24)
                              | ((uint32_t) sb[(s - 2) & MASK_S] << 16)
                              | ((uint32_t) sb[(s - 1) & MASK_S] << 8)
                              |  (uint32_t) sb[s];
            const uint32_t c4 = dev_ait3v_coarse(st, s & 3);
            const uint32_t f4 = (fw[s >> 3] >> (s & 7)) & 0x01010101u;
            for (int l = 0; l < 4; ++l) {
                const int ci = (int) ((c4 >> (8 * l)) & 0xFFu);
                const int fi = (int) ((f4 >> (8 * l)) & 1u);
                dst[4 * s + l] = ((float) (AIT3V_SC * ci + AIT3V_DELTA * fi) - AIT3V_CENTRE) * d;
            }
        }
    } else if constexpr (FMT == 5) { // AIT3V2, B = 256/512, SOA-16
        constexpr int N_PAIRS = B / 2, ROW_WORDS = (B == 512) ? 48 : 24, BLK_B = 16 * ROW_WORDS * 4;
        const int n_blk = K / B;
        const size_t pay_b = (size_t) n_blk * BLK_B, slab_b = pay_b + 32u;
        const uint32_t * bw_soa = reinterpret_cast<const uint32_t *>(w_out + (size_t) slab * slab_b + (size_t) blk * BLK_B);
        for (int p = tid; p < N_PAIRS; p += 256) {
            const int bit = p * 6, wi = bit >> 5, sh = bit & 31;
            const uint32_t lo = bw_soa[wi * 16 + r_loc];
            const uint32_t hi = bw_soa[((wi + 1 == ROW_WORDS) ? 0 : (wi + 1)) * 16 + r_loc];
            const uint32_t s  = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT3V2_MASK;
            float q0, q1; dev_ih4_alt_q01(s * AIT3V2_K_MULT, q0, q1);
            dst[2 * p + 0] = (q0 - AIT3V2_CENTRE) * d;
            dst[2 * p + 1] = (q1 - AIT3V2_CENTRE) * d;
        }
    } else if constexpr (FMT == 6) { // AIT35V2, B = 256/512, SOA-16
        constexpr int N_PAIRS = B / 2, ROW_WORDS = (B == 512) ? 56 : 28, BLK_B = 16 * ROW_WORDS * 4;
        const int n_blk = K / B;
        const size_t pay_b = (size_t) n_blk * BLK_B, slab_b = pay_b + 64u;
        const uint32_t * bw_soa = reinterpret_cast<const uint32_t *>(w_out + (size_t) slab * slab_b + (size_t) blk * BLK_B);
        for (int p = tid; p < N_PAIRS; p += 256) {
            const int bit = p * 7, wi = bit >> 5, sh = bit & 31;
            const uint32_t lo = bw_soa[wi * 16 + r_loc];
            const uint32_t hi = bw_soa[((wi + 1 == ROW_WORDS) ? 0 : (wi + 1)) * 16 + r_loc];
            const uint32_t s  = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT35V2_MASK;
            float q0, q1; dev_ih4_alt_q01(s * AIT35V2_K_MULT, q0, q1);
            dst[2 * p + 0] = (q0 - AIT35V2_CENTRE) * d;
            dst[2 * p + 1] = (q1 - AIT35V2_CENTRE) * d;
        }
    } else if constexpr (FMT == 7) { // AIT25V2, B = 256/512, SOA-16
        constexpr int N_PAIRS = B / 2, ROW_WORDS = (B == 512) ? 40 : 20, BLK_B = 16 * ROW_WORDS * 4;
        const int n_blk = K / B;
        const size_t pay_b = (size_t) n_blk * BLK_B, slab_b = pay_b + 64u;
        const uint32_t * bw_soa = reinterpret_cast<const uint32_t *>(w_out + (size_t) slab * slab_b + (size_t) blk * BLK_B);
        for (int p = tid; p < N_PAIRS; p += 256) {
            const int bit = p * 5, wi = bit >> 5, sh = bit & 31;
            const uint32_t lo = bw_soa[wi * 16 + r_loc];
            const uint32_t hi = bw_soa[((wi + 1 == ROW_WORDS) ? 0 : (wi + 1)) * 16 + r_loc];
            const uint32_t s  = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT25V2_MASK;
            const uint32_t pr = s * AIT25V2_K_MULT;
            const uint32_t dd = pr - 15u * ((pr >> 4) & 0x0F0F0F0Fu);
            dst[2 * p + 0] = ((float) ((dd & 0xFFu) + ((dd >> 16) & 0xFFu)) - AIT25V2_CENTRE) * d;
            dst[2 * p + 1] = ((float) (((dd >> 8) & 0xFFu) + (dd >> 24)) - AIT25V2_CENTRE) * d;
        }
    } else { // AIT35V, B = 256/512
        constexpr int N_PAIRS = B / 2, ROW_WORDS = (B == 512) ? 56 : 28, ROW_BYTES = ROW_WORDS * 4, BLK_B = 16 * ROW_BYTES;
        const int n_blk = K / B;
        const size_t pay_b = (size_t) n_blk * BLK_B, slab_b = pay_b + 64u;
        const uint32_t * rw = reinterpret_cast<const uint32_t *>(w_out + (size_t) slab * slab_b + (size_t) blk * BLK_B + (size_t) r_loc * ROW_BYTES);
        for (int p = tid; p < N_PAIRS; p += 256) {
            const int bit = p * 7, wi = bit >> 5, sh = bit & 31;
            const uint32_t lo = rw[wi], hi = rw[(wi + 1 == ROW_WORDS) ? 0 : (wi + 1)];
            const uint32_t s  = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT35V_MASK;
            int q0, q1; dev_ait35_pair_q(s, ((N_PAIRS - 1) - p) & 3, q0, q1);
            dst[2 * p + 0] = ((float) q0 - AIT35V_CENTRE) * d;
            dst[2 * p + 1] = ((float) q1 - AIT35V_CENTRE) * d;
        }
    }
}

// Accumulate exact (u_b^T H_b y_b, u_b^T H_b u_b) per row/segment into num[M*n_seg], den[M*n_seg].
__global__ void __launch_bounds__(256) k_aitvl_h_scale_acc(
        const float * __restrict__ u_blk,  // [M, B] unscaled
        const float * __restrict__ y_blk,  // [M, B]
        const float * __restrict__ H_blk,  // [B, B]
        double      * __restrict__ num,
        double      * __restrict__ den,
        int M, int B, int seg, int n_seg,
        int exp_rows = 0, int h_stride = 0) {
    const int row = blockIdx.x;
    if (row >= M) return;
    if (H_blk) H_blk += aitvl_exp_off(row, exp_rows, h_stride);
    const int tid = threadIdx.x;
    const float * ur = u_blk + (size_t) row * B;
    const float * yr = y_blk + (size_t) row * B;
    double lnum = 0.0, lden = 0.0;
    for (int i = tid; i < B; i += 256) {
        const float * Hi = H_blk + (size_t) i * B;
        double hy = 0.0, hu = 0.0;
        for (int j = 0; j < B; ++j) {
            const double hij = (double) Hi[j];
            hy += hij * (double) yr[j];
            hu += hij * (double) ur[j];
        }
        lnum += (double) ur[i] * hy;
        lden += (double) ur[i] * hu;
    }
    const int warp = tid >> 5, lane = tid & 31;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lnum += __shfl_xor_sync(0xFFFFFFFFu, lnum, off);
        lden += __shfl_xor_sync(0xFFFFFFFFu, lden, off);
    }
    __shared__ double s_n[8], s_d[8];
    if (lane == 0) { s_n[warp] = lnum; s_d[warp] = lden; }
    __syncthreads();
    if (tid == 0) {
        double sn = 0.0, sd = 0.0;
        for (int w = 0; w < 8; ++w) { sn += s_n[w]; sd += s_d[w]; }
        num[(size_t) row * n_seg + seg] += sn;
        den[(size_t) row * n_seg + seg] += sd;
    }
}

__global__ void k_aitvl_write_h_scales(
        const double * __restrict__ num,
        const double * __restrict__ den,
        const float  * __restrict__ d_fallback,
        float        * __restrict__ d_f32_out,
        uint8_t      * __restrict__ w_out,
        int fmt, int M, int K, int n_seg) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * n_seg) return;
    const int row = idx / n_seg, seg = idx % n_seg;
    const float fb = d_fallback[idx];
    const float df = (den[idx] > 1e-18 && num[idx] > 0.0) ? (float) (num[idx] / den[idx]) : fb;
    float out_f = fb;
    if (fmt == 4 || fmt == 6 || fmt == 7) { // AIT35V / AIT35V2 / AIT25V2 use FP32 scales
        out_f = (isfinite(df) && df > 0.0f) ? df : fb;
        const int R = (K % 512 == 0) ? 512 : 256;
        const size_t blk_sz = (fmt == 7) ? 1280u : 1792u;
        const size_t pay_b = (size_t) (K / R) * (size_t) ((R / 256) * blk_sz);
        reinterpret_cast<float *>(w_out + (size_t) (row >> 4) * (pay_b + 64u) + pay_b)[row & 15] = out_f;
    } else {
        half dh = __float2half_rn(df);
        const float dfh = __half2float(dh);
        if (!isfinite(dfh) || dfh <= 0.0f) { dh = __float2half_rn(fb); }
        out_f = __half2float(dh);
        if (fmt == 0) {
            const size_t pay_b = (size_t) (K / 256) * AIT175V_BLOCK_BYTES;
            reinterpret_cast<half *>(w_out + (size_t) (row >> 4) * (pay_b + 96u) + pay_b + 64u)[row & 15] = dh;
        } else if (fmt == 1) {
            const size_t pay_b = (size_t) 16 * (K / 4);
            reinterpret_cast<half *>(w_out + (size_t) (row >> 4) * (pay_b + 96u) + pay_b + 64u)[row & 15] = dh;
        } else if (fmt == 2) {
            const int R = (K % 512 == 0) ? 512 : 256;
            const size_t pay_b = (size_t) (K / R) * (size_t) ((R / 256) * 1280u);
            reinterpret_cast<half *>(w_out + (size_t) (row >> 4) * (pay_b + (size_t) 32u * n_seg) + pay_b)[(row & 15) * n_seg + seg] = dh;
        } else if (fmt == 3 || fmt == 5) {
            const int R = (K % 512 == 0) ? 512 : 256;
            const size_t pay_b = (size_t) (K / R) * (size_t) ((R / 256) * 1536u);
            reinterpret_cast<half *>(w_out + (size_t) (row >> 4) * (pay_b + 32u) + pay_b)[row & 15] = dh;
        }
    }
    if (d_f32_out) d_f32_out[idx] = out_f;
}

__global__ void k_aitvl_store_err_blk(
        const float * __restrict__ W_rot,   // [M, K]
        const float * __restrict__ Q_blk,   // [M, B]
        float       * __restrict__ E_all,   // [M, K]
        int M, int K, int k0, int B) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t tot = (int64_t) M * B;
    if (idx >= tot) return;
    const int r = (int) (idx / B), c = (int) (idx - (int64_t) r * B);
    E_all[(size_t) r * K + k0 + c] = W_rot[(size_t) r * K + k0 + c] - Q_blk[idx];
}

__global__ void k_aitvl_copy_blk_to_mat(
        const float * __restrict__ blk_in, float * __restrict__ mat_out,
        int M, int K, int k0, int B) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t) M * B) return;
    const int r = (int) (idx / B), c = (int) (idx - (int64_t) r * B);
    mat_out[(size_t) r * K + k0 + c] = blk_in[idx];
}

__global__ void k_aitvl_copy_mat_to_blk(
        const float * __restrict__ mat_in, float * __restrict__ blk_out,
        int M, int K, int k0, int B) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t) M * B) return;
    const int r = (int) (idx / B), c = (int) (idx - (int64_t) r * B);
    blk_out[idx] = mat_in[(size_t) r * K + k0 + c];
}

__global__ void k_aitvl_read_slab_scales(
        const uint8_t * __restrict__ w_out, float * __restrict__ d_sc,
        int fmt, int M, int K, int n_seg) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * n_seg) return;
    const int row = idx / n_seg, seg = idx % n_seg;
    const int slab = row >> 4, r_loc = row & 15;
    if (fmt == 0) {
        const size_t pay_b = (size_t) (K / 256) * AIT175V_BLOCK_BYTES;
        d_sc[idx] = __half2float(reinterpret_cast<const half *>(w_out + (size_t) slab * (pay_b + 96u) + pay_b + 64u)[r_loc]);
    } else if (fmt == 1) {
        const size_t pay_b = (size_t) 16 * (K / 4);
        d_sc[idx] = __half2float(reinterpret_cast<const half *>(w_out + (size_t) slab * (pay_b + 96u) + pay_b + 64u)[r_loc]);
    } else if (fmt == 2) {
        const int R = (K % 512 == 0) ? 512 : 256;
        const size_t pay_b = (size_t) (K / R) * (size_t) ((R / 256) * 1280u);
        d_sc[idx] = __half2float(reinterpret_cast<const half *>(w_out + (size_t) slab * (pay_b + (size_t) 32u * n_seg) + pay_b)[r_loc * n_seg + seg]);
    } else if (fmt == 3 || fmt == 5) {
        const int R = (K % 512 == 0) ? 512 : 256;
        const size_t pay_b = (size_t) (K / R) * (size_t) ((R / 256) * 1536u);
        d_sc[idx] = __half2float(reinterpret_cast<const half *>(w_out + (size_t) slab * (pay_b + 32u) + pay_b)[r_loc]);
    } else {
        const int R = (K % 512 == 0) ? 512 : 256;
        const size_t blk_sz = (fmt == 7) ? 1280u : 1792u;
        const size_t pay_b = (size_t) (K / R) * (size_t) ((R / 256) * blk_sz);
        d_sc[idx] = reinterpret_cast<const float *>(w_out + (size_t) slab * (pay_b + 64u) + pay_b)[r_loc];
    }
}

static __device__ __forceinline__ int dev_ai4_sign_neg(int i) {
    const int w = i >> 5;
    const uint32_t word = (w == 0) ? 0x9e3779b9u
                        : (w == 1) ? 0x7f4a7c15u
                        : (w == 2) ? 0xf39cc060u
                        : (w == 3) ? 0x5ced2a1bu
                        : (w == 4) ? 0x6a09e667u
                        : (w == 5) ? 0xbb67ae85u
                        : (w == 6) ? 0x3c6ef372u
                        :            0xa54ff53au;
    return (int) ((word >> (i & 31)) & 1u);
}

static __device__ __forceinline__ void dev_fwht256_smem(float * s_y, int tid) {
    #pragma unroll
    for (int stage = 0; stage < 8; ++stage) {
        if (tid < 128) {
            const int h = 1 << stage;
            const int i = ((tid >> stage) << (stage + 1)) | (tid & (h - 1));
            const float a = s_y[i];
            const float b = s_y[i + h];
            s_y[i]     = a + b;
            s_y[i + h] = a - b;
        }
        __syncthreads();
    }
}

static __global__ void __launch_bounds__(256) k_aitvl_inv_scale_cols(
        float * __restrict__ W,
        const float * __restrict__ pis,
        int64_t M, int64_t K) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= K) return;
    const float p = pis[c];
    const float inv = (p != 0.0f) ? __fdiv_rn(1.0f, p) : 1.0f;
    for (int64_t r = blockIdx.y; r < M; r += gridDim.y) {
        W[(size_t) r * (size_t) K + (size_t) c] *= inv;
    }
}

static __global__ void __launch_bounds__(256) k_aitvl_rot256(
        const float * __restrict__ src,
        float * __restrict__ dst,
        int M, int K,
        const float * __restrict__ pis = nullptr) {
    const int b256 = blockIdx.x;
    const int tid = threadIdx.x;
    const float s = dev_ai4_sign_neg(tid) ? -0.0625f : 0.0625f;
    float inv_p = 1.0f;
    if (pis) {
        const float p = pis[(size_t) b256 * 256u + (size_t) tid];
        inv_p = (p != 0.0f) ? __fdiv_rn(1.0f, p) : 1.0f;
    }
    __shared__ float s_y[256];
    for (int row = blockIdx.y; row < M; row += gridDim.y) {
        const size_t off = (size_t) row * (size_t) K + (size_t) b256 * 256u + (size_t) tid;
        s_y[tid] = (src[off] * inv_p) * s;
        __syncthreads();
        dev_fwht256_smem(s_y, tid);
        dst[off] = s_y[tid];
        __syncthreads();
    }
}

static __global__ void __launch_bounds__(256) k_aitvl_init_scales(
        const float * __restrict__ x_rot,
        const float * __restrict__ col_w,
        float * __restrict__ d_init,
        int M, int K, int n_seg, bool is_ait25v, float def_unit,
        int exp_rows = 0, int cw_stride = 0) {
    const int seg = blockIdx.x;
    if (seg >= n_seg) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int k0 = is_ait25v ? (seg * AIT25V_K_SEG) : 0;
    const int k1 = is_ait25v ? min(k0 + AIT25V_K_SEG, K) : K;
    __shared__ double s_ss[8], s_ws[8];
    for (int row = blockIdx.y; row < M; row += gridDim.y) {
        const float * xr = x_rot + (size_t) row * (size_t) K;
        const float * cw_row = col_w ? (col_w + aitvl_exp_off(row, exp_rows, cw_stride)) : nullptr;
        double lss = 0.0, lws = 0.0;
        for (int i = k0 + tid; i < k1; i += 256) {
            const double w = cw_row ? (double) cw_row[i] : 1.0;
            const double v = (double) xr[i];
            lss += w * v * v;
            lws += w;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lss += __shfl_xor_sync(0xFFFFFFFFu, lss, off);
            lws += __shfl_xor_sync(0xFFFFFFFFu, lws, off);
        }
        if (lane == 0) { s_ss[warp] = lss; s_ws[warp] = lws; }
        __syncthreads();
        if (tid == 0) {
            double ss = 0.0, ws = 0.0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) { ss += s_ss[w]; ws += s_ws[w]; }
            const float rms = (ws > 0.0) ? (float) sqrt(ss / ws) : 0.0f;
            d_init[(size_t) row * (size_t) n_seg + (size_t) seg] = (rms > 1e-12f) ? (rms * def_unit) : 0.0f;
        }
        __syncthreads();
    }
}

// Full-slab CUDA dequantizer matching ggml_aitvl_dequantize_slab bit-for-bit
// for all 8 Vernier codecs (both R=512 and R=256 where applicable).
// Launch grid: dim3(K / 256, min(nr, 65535)), block: 256.
template <int FMT, int R>
static __global__ void __launch_bounds__(256) k_aitvl_dequant_slabs(
        const uint8_t * __restrict__ w_in,
        float * __restrict__ q_out,
        int nr, int K, int n_seg) {
    const int b256 = blockIdx.x;
    const int tid = threadIdx.x;
    const float unrot_s = dev_ai4_sign_neg(tid) ? -0.0625f : 0.0625f;
    __shared__ float s_y[256];

    for (int row = blockIdx.y; row < nr; row += gridDim.y) {
        const int slab = row >> 4;
        const int r_loc = row & 15;

        if constexpr (FMT == 0) { // AIT175V
            const int n_blk = K / 256;
            const size_t pay_b = (size_t) n_blk * AIT175V_BLOCK_BYTES;
            const size_t slab_b = pay_b + 96u;
            const uint8_t * sp = w_in + (size_t) slab * slab_b;
            const uint8_t * bp = sp + (size_t) b256 * AIT175V_BLOCK_BYTES;
            const uint32_t * cw = reinterpret_cast<const uint32_t *>(bp);
            const uint32_t * fw = reinterpret_cast<const uint32_t *>(bp + AIT175V_COARSE_BYTES);
            const uint32_t tails_r = reinterpret_cast<const uint32_t *>(sp + pay_b)[r_loc];
            const float d = __half2float(reinterpret_cast<const half *>(sp + pay_b + 64u)[r_loc]);
            const uint32_t nxt0 = (b256 + 1 < n_blk)
                ? reinterpret_cast<const uint32_t *>(bp + AIT175V_BLOCK_BYTES)[r_loc]
                : tails_r;
            if (tid < 64) {
                const int bit = tid * 3, wi = bit >> 5, sh = bit & 31;
                const uint32_t lo = cw[wi * 16 + r_loc];
                const uint32_t hi = (wi + 1 < 6) ? cw[(wi + 1) * 16 + r_loc] : nxt0;
                const uint32_t st = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT175V_MASK;
                const uint32_t c4 = dev_ait175_q4(st);
                const uint32_t f4 = (fw[(tid >> 3) * 16 + r_loc] >> (tid & 7)) & 0x01010101u;
                const uint32_t q4 = c4 + f4 * AIT175V_DELTA;
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
                    s_y[4 * tid + l] = d * ((float) ((q4 >> (8 * l)) & 0xFFu) - AIT175V_CENTRE);
                }
            }
        } else if constexpr (FMT == 1) { // AIT2V
            const int n_steps = K / 4;
            const size_t pay_b = (size_t) 16 * (size_t) n_steps;
            const size_t slab_b = pay_b + 96u;
            const uint8_t * sp = w_in + (size_t) slab * slab_b;
            const uint8_t * wr = sp + (size_t) r_loc * (size_t) n_steps;
            const uint32_t tl = reinterpret_cast<const uint32_t *>(sp + pay_b)[r_loc];
            const float d = __half2float(reinterpret_cast<const half *>(sp + pay_b + 64u)[r_loc]);
            if (tid < 64) {
                const int s = b256 * 64 + tid;
                const uint32_t b0 = wr[s];
                const uint32_t b1 = (s + 1 < n_steps) ? wr[s + 1] : ((tl >> ((s + 1 - n_steps) * 8)) & 0xFFu);
                const uint32_t b2 = (s + 2 < n_steps) ? wr[s + 2] : ((tl >> ((s + 2 - n_steps) * 8)) & 0xFFu);
                const uint32_t b3 = (s + 3 < n_steps) ? wr[s + 3] : ((tl >> ((s + 3 - n_steps) * 8)) & 0xFFu);
                const uint32_t q = dev_ait2v_q4(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
                    s_y[4 * tid + l] = d * ((float) ((q >> (8 * l)) & 0xFFu) - AIT2V_CENTRE);
                }
            }
        } else if constexpr (FMT == 2) { // AIT25V
            constexpr int STEPS = R / 2, WORDS = (R == 512) ? 40 : 20, NBITS = STEPS * 5;
            const int n_blk = K / R;
            const size_t pay_b = (size_t) n_blk * (size_t) WORDS * 64u;
            const size_t slab_b = pay_b + (size_t) 32u * (size_t) n_seg;
            const uint8_t * sp = w_in + (size_t) slab * slab_b;
            const int blk = (R == 512) ? (b256 >> 1) : b256;
            const int seg = (b256 * 256) / AIT25V_K_SEG;
            const float d = __half2float(reinterpret_cast<const half *>(sp + pay_b)[r_loc * n_seg + seg]);
            const uint32_t * wb = reinterpret_cast<const uint32_t *>(sp) + (size_t) blk * (size_t) WORDS * 16u;
            if (tid < 128) {
                const int st = ((R == 512) ? ((b256 & 1) * 128) : 0) + tid;
                const int start = (st * 5 - (AIT25V_L_BITS - 5) + NBITS) % NBITS;
                const int wi = start >> 5, sh = start & 31;
                const uint32_t lo = wb[wi * 16 + r_loc];
                const uint32_t hi = wb[((wi + 1 == WORDS) ? 0 : (wi + 1)) * 16 + r_loc];
                const uint32_t sL = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT25V_MASK;
                const uint32_t sr = dev_ait25_pair_q(sL);
                const int w0 = (int) (sr & 0xFFu) + (int) ((sr >> 8) & 0xFFu);
                const int w1 = (int) ((sr >> 16) & 0xFFu) + (int) (sr >> 24);
                s_y[2 * tid + 0] = d * ((float) w0 - AIT25V_CENTRE);
                s_y[2 * tid + 1] = d * ((float) w1 - AIT25V_CENTRE);
            }
        } else if constexpr (FMT == 3) { // AIT3V
            constexpr int N_STEPS = R / 4, MASK_S = N_STEPS - 1;
            constexpr int CW_WORDS = R / 16, FW_WORDS = R / 32;
            constexpr int CW_BYTES = 16 * CW_WORDS * 4, BLK_B = (R / 256) * 1536;
            const int n_blk = K / R;
            const size_t pay_b = (size_t) n_blk * (size_t) BLK_B;
            const size_t slab_b = pay_b + 32u;
            const uint8_t * sp = w_in + (size_t) slab * slab_b;
            const float d = __half2float(reinterpret_cast<const half *>(sp + pay_b)[r_loc]);
            const int blk = (R == 512) ? (b256 >> 1) : b256;
            const uint8_t * bp = sp + (size_t) blk * (size_t) BLK_B;
            const uint8_t * sb_ptr = bp + (size_t) r_loc * (size_t) CW_WORDS * 4u;
            const uint32_t * fw = reinterpret_cast<const uint32_t *>(bp + CW_BYTES) + (size_t) r_loc * (size_t) FW_WORDS;
            if (tid < 64) {
                const int s = ((R == 512) ? ((b256 & 1) * 64) : 0) + tid;
                const uint32_t st = ((uint32_t) sb_ptr[(s - 3) & MASK_S] << 24)
                                  | ((uint32_t) sb_ptr[(s - 2) & MASK_S] << 16)
                                  | ((uint32_t) sb_ptr[(s - 1) & MASK_S] << 8)
                                  |  (uint32_t) sb_ptr[s];
                const uint32_t c4 = dev_ait3v_coarse(st, s & 3);
                const uint32_t f4 = (fw[s >> 3] >> (s & 7)) & 0x01010101u;
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const uint32_t c = (c4 >> (8 * l)) & 0xFFu;
                    const uint32_t f = (f4 >> (8 * l)) & 0x01u;
                    s_y[4 * tid + l] = d * ((float) (AIT3V_SC * c + AIT3V_DELTA * f) - AIT3V_CENTRE);
                }
            }
        } else if constexpr (FMT == 4) { // AIT35V
            constexpr int N_PAIRS = R / 2, ROW_WORDS = (R == 512) ? 56 : 28;
            constexpr int ROW_BYTES = ROW_WORDS * 4, BLK_B = 16 * ROW_BYTES;
            const int n_blk = K / R;
            const size_t pay_b = (size_t) n_blk * (size_t) BLK_B;
            const size_t slab_b = pay_b + 64u;
            const uint8_t * sp = w_in + (size_t) slab * slab_b;
            const float d = reinterpret_cast<const float *>(sp + pay_b)[r_loc];
            const int blk = (R == 512) ? (b256 >> 1) : b256;
            const uint32_t * rw = reinterpret_cast<const uint32_t *>(sp + (size_t) blk * (size_t) BLK_B + (size_t) r_loc * (size_t) ROW_BYTES);
            if (tid < 128) {
                const int p = ((R == 512) ? ((b256 & 1) * 128) : 0) + tid;
                const int bit = p * 7, wi = bit >> 5, sh = bit & 31;
                const uint32_t lo = rw[wi];
                const uint32_t hi = rw[(wi + 1 == ROW_WORDS) ? 0 : (wi + 1)];
                const uint32_t s = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT35V_MASK;
                int q0, q1;
                dev_ait35_pair_q(s, ((N_PAIRS - 1) - p) & 3, q0, q1);
                s_y[2 * tid + 0] = d * ((float) q0 - AIT35V_CENTRE);
                s_y[2 * tid + 1] = d * ((float) q1 - AIT35V_CENTRE);
            }
        } else if constexpr (FMT == 5) { // AIT3V2 (SOA-16, FP16 scale)
            constexpr int ROW_WORDS = (R == 512) ? 48 : 24, BLK_B = 16 * ROW_WORDS * 4;
            const int n_blk = K / R;
            const size_t pay_b = (size_t) n_blk * (size_t) BLK_B;
            const size_t slab_b = pay_b + 32u;
            const uint8_t * sp = w_in + (size_t) slab * slab_b;
            const float d = __half2float(reinterpret_cast<const half *>(sp + pay_b)[r_loc]);
            const int blk = (R == 512) ? (b256 >> 1) : b256;
            const uint32_t * bw_soa = reinterpret_cast<const uint32_t *>(sp + (size_t) blk * (size_t) BLK_B);
            if (tid < 128) {
                const int p = ((R == 512) ? ((b256 & 1) * 128) : 0) + tid;
                const int bit = p * 6, wi = bit >> 5, sh = bit & 31;
                const uint32_t lo = bw_soa[wi * 16 + r_loc];
                const uint32_t hi = bw_soa[((wi + 1 == ROW_WORDS) ? 0 : (wi + 1)) * 16 + r_loc];
                const uint32_t s = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT3V2_MASK;
                float q0, q1;
                dev_ih4_alt_q01(s * AIT3V2_K_MULT, q0, q1);
                s_y[2 * tid + 0] = d * (q0 - AIT3V2_CENTRE);
                s_y[2 * tid + 1] = d * (q1 - AIT3V2_CENTRE);
            }
        } else if constexpr (FMT == 6) { // AIT35V2 (SOA-16, FP32 scale)
            constexpr int ROW_WORDS = (R == 512) ? 56 : 28, BLK_B = 16 * ROW_WORDS * 4;
            const int n_blk = K / R;
            const size_t pay_b = (size_t) n_blk * (size_t) BLK_B;
            const size_t slab_b = pay_b + 64u;
            const uint8_t * sp = w_in + (size_t) slab * slab_b;
            const float d = reinterpret_cast<const float *>(sp + pay_b)[r_loc];
            const int blk = (R == 512) ? (b256 >> 1) : b256;
            const uint32_t * bw_soa = reinterpret_cast<const uint32_t *>(sp + (size_t) blk * (size_t) BLK_B);
            if (tid < 128) {
                const int p = ((R == 512) ? ((b256 & 1) * 128) : 0) + tid;
                const int bit = p * 7, wi = bit >> 5, sh = bit & 31;
                const uint32_t lo = bw_soa[wi * 16 + r_loc];
                const uint32_t hi = bw_soa[((wi + 1 == ROW_WORDS) ? 0 : (wi + 1)) * 16 + r_loc];
                const uint32_t s = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT35V2_MASK;
                float q0, q1;
                dev_ih4_alt_q01(s * AIT35V2_K_MULT, q0, q1);
                s_y[2 * tid + 0] = d * (q0 - AIT35V2_CENTRE);
                s_y[2 * tid + 1] = d * (q1 - AIT35V2_CENTRE);
            }
        } else { // FMT == 7: AIT25V2 (SOA-16, FP32 scale)
            constexpr int ROW_WORDS = (R == 512) ? 40 : 20, BLK_B = 16 * ROW_WORDS * 4;
            const int n_blk = K / R;
            const size_t pay_b = (size_t) n_blk * (size_t) BLK_B;
            const size_t slab_b = pay_b + 64u;
            const uint8_t * sp = w_in + (size_t) slab * slab_b;
            const float d = reinterpret_cast<const float *>(sp + pay_b)[r_loc];
            const int blk = (R == 512) ? (b256 >> 1) : b256;
            const uint32_t * bw_soa = reinterpret_cast<const uint32_t *>(sp + (size_t) blk * (size_t) BLK_B);
            if (tid < 128) {
                const int p = ((R == 512) ? ((b256 & 1) * 128) : 0) + tid;
                const int bit = p * 5, wi = bit >> 5, sh = bit & 31;
                const uint32_t lo = bw_soa[wi * 16 + r_loc];
                const uint32_t hi = bw_soa[((wi + 1 == ROW_WORDS) ? 0 : (wi + 1)) * 16 + r_loc];
                const uint32_t s = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT25V2_MASK;
                float q0, q1;
                dev_ih4_alt_q01(s * AIT25V2_K_MULT, q0, q1);
                s_y[2 * tid + 0] = d * (q0 - AIT25V2_CENTRE);
                s_y[2 * tid + 1] = d * (q1 - AIT25V2_CENTRE);
            }
        }

        __syncthreads();
        dev_fwht256_smem(s_y, tid);
        q_out[(size_t) row * (size_t) K + (size_t) b256 * 256u + (size_t) tid] = s_y[tid] * unrot_s;
        __syncthreads();
    }
}

static bool aitvl_launch_dequant_slabs(
        int fmt_id, const uint8_t * d_w, float * d_Q, int nr, int K, int n_seg, cudaStream_t stream = 0) {
    const int n_b256 = K / 256;
    if (nr <= 0 || n_b256 <= 0) return false;
    const int R = ggml_aitvl_ring_k(K);
    const dim3 grid((unsigned) n_b256, (unsigned) std::min(nr, 65535));
    if (fmt_id == 0) {
        k_aitvl_dequant_slabs<0, 256><<<grid, 256, 0, stream>>>(d_w, d_Q, nr, K, n_seg);
    } else if (fmt_id == 1) {
        k_aitvl_dequant_slabs<1, 256><<<grid, 256, 0, stream>>>(d_w, d_Q, nr, K, n_seg);
    } else if (fmt_id == 2) {
        if (R == 512) k_aitvl_dequant_slabs<2, 512><<<grid, 256, 0, stream>>>(d_w, d_Q, nr, K, n_seg);
        else          k_aitvl_dequant_slabs<2, 256><<<grid, 256, 0, stream>>>(d_w, d_Q, nr, K, n_seg);
    } else if (fmt_id == 3) {
        if (R == 512) k_aitvl_dequant_slabs<3, 512><<<grid, 256, 0, stream>>>(d_w, d_Q, nr, K, n_seg);
        else          k_aitvl_dequant_slabs<3, 256><<<grid, 256, 0, stream>>>(d_w, d_Q, nr, K, n_seg);
    } else if (fmt_id == 4) {
        if (R == 512) k_aitvl_dequant_slabs<4, 512><<<grid, 256, 0, stream>>>(d_w, d_Q, nr, K, n_seg);
        else          k_aitvl_dequant_slabs<4, 256><<<grid, 256, 0, stream>>>(d_w, d_Q, nr, K, n_seg);
    } else if (fmt_id == 5) {
        if (R == 512) k_aitvl_dequant_slabs<5, 512><<<grid, 256, 0, stream>>>(d_w, d_Q, nr, K, n_seg);
        else          k_aitvl_dequant_slabs<5, 256><<<grid, 256, 0, stream>>>(d_w, d_Q, nr, K, n_seg);
    } else if (fmt_id == 6) {
        if (R == 512) k_aitvl_dequant_slabs<6, 512><<<grid, 256, 0, stream>>>(d_w, d_Q, nr, K, n_seg);
        else          k_aitvl_dequant_slabs<6, 256><<<grid, 256, 0, stream>>>(d_w, d_Q, nr, K, n_seg);
    } else if (fmt_id == 7) {
        if (R == 512) k_aitvl_dequant_slabs<7, 512><<<grid, 256, 0, stream>>>(d_w, d_Q, nr, K, n_seg);
        else          k_aitvl_dequant_slabs<7, 256><<<grid, 256, 0, stream>>>(d_w, d_Q, nr, K, n_seg);
    } else {
        return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

static __global__ void __launch_bounds__(256) k_aitvl_sub_err(
        const float * __restrict__ W_s_blk,
        const float * __restrict__ Q_blk,
        float * __restrict__ E_blk,
        size_t n_elems) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n_elems) {
        E_blk[idx] = W_s_blk[idx] - Q_blk[idx];
    }
}

static float host_w_rms(const float * x, const float * cw, int64_t n) {
    double ss = 0.0, ws = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double w = cw ? (double) cw[i] : 1.0;
        ss += w * (double) x[i] * (double) x[i];
        ws += w;
    }
    return (ws > 0.0) ? (float) std::sqrt(ss / ws) : 0.0f;
}

} // namespace

// =================================================================================================
// AIT1.75V (type 138, IH3_4BIT_D16, gen_id=0, L=20) — Exact Global Linear-Stream Viterbi Encoder
//   Writes directly into ggml per-16-row slab layout:
//     [W_pay: n_blk * 896 B][W_tail: 16 * u32][D_row: 16 * f16]
// =================================================================================================

static __device__ __forceinline__ uint32_t ait175v_dev_coarse(uint32_t st) {
    const uint32_t a = (st & AIT175V_MASK) * AIT175V_K0;
    return (a - 15u * ((a >> 4) & 0x0F0F0F0Fu)) + (__umulhi(a, AIT175V_K1) & 0x0F0F0F0Fu);
}

// Safe per-launch VRAM budget derived from live cudaMemGetInfo headroom.
// Reserves max(512 MiB, total/8) and uses at most 75% of the remaining free VRAM, capped at cap_bytes.
[[maybe_unused]] static size_t aitvl_safe_vram_budget_bytes(size_t cap_bytes) {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || total_b == 0) {
        return std::min<size_t>(cap_bytes, 256ULL << 20);
    }
    const size_t reserve = std::max<size_t>(512ULL << 20, total_b / 8u);
    if (free_b <= reserve) {
        return 0u;
    }
    const size_t usable = ((free_b - reserve) / 4u) * 3u;
    return std::min(cap_bytes, usable);
}

// Fast pruned-beam backward-stepping AIT1.75V (L=20) encoder with exact 17-bit state deduplication.
// Dynamic SMEM: st_cur[M_BEAM], st_nxt[M_BEAM], co_cur[M_BEAM], co_nxt[M_BEAM],
//               cand_c[NC], cand_st[NC], s_seen[4096], cand_p[NC], cand_b[NC]
//   M_BEAM=256, T_PER_P=4 -> 31,744 B (default 48 KiB SMEM)
//   M_BEAM=512, T_PER_P=4 -> 47,104 B (default 48 KiB SMEM, 2 CTAs/SM on sm_86)
//   M_BEAM=1024, T_PER_P=4 -> 77,824 B (opt-in dynamic SMEM on sm_86)
template <int M_BEAM, int T_PER_P, int ITERS_THR>
static __global__ void __launch_bounds__(256) k_ait175v_enc_beam(
        const float * __restrict__ X,
        const float * __restrict__ col_w,
        const float * __restrict__ d_in,
        uint8_t     * __restrict__ W_base,
        uint16_t    * __restrict__ bp_p_buf,
        uint8_t     * __restrict__ bp_s_buf,
        int M, int K, int row_off,
        int exp_rows = 0, int cw_stride = 0) {
    constexpr int L       = AIT175V_L_BITS;
    constexpr int S       = 1 << (L - 3); // 131,072
    constexpr uint32_t MASK   = AIT175V_MASK;
    constexpr uint32_t MASK_G = (uint32_t) (S - 1);
    constexpr uint32_t STRIDE = (uint32_t) (S / M_BEAM);
    constexpr int NC      = M_BEAM * T_PER_P;
    constexpr int BLOCK   = 256;
    static_assert(S % M_BEAM == 0, "M_BEAM must divide 131072");
    static_assert(T_PER_P >= 1 && T_PER_P <= 8, "T_PER_P must be in [1, 8]");

    extern __shared__ uint8_t dyn_smem[];
    uint32_t * st_cur  = reinterpret_cast<uint32_t *>(dyn_smem);
    uint32_t * st_nxt  = st_cur + M_BEAM;
    float    * co_cur  = reinterpret_cast<float *>(st_nxt + M_BEAM);
    float    * co_nxt  = co_cur + M_BEAM;
    float    * cand_c  = co_nxt + M_BEAM;
    uint32_t * cand_st = reinterpret_cast<uint32_t *>(cand_c + NC);
    uint32_t * s_seen  = cand_st + NC; // 4096 uint32_t = exact 131,072-bit state set (16 KiB)
    uint16_t * cand_p  = reinterpret_cast<uint16_t *>(s_seen + 4096);
    uint8_t  * cand_b  = reinterpret_cast<uint8_t *>(cand_p + NC);

    __shared__ float s_mn[8], s_mx[8], thr_lo, thr_hi, s_base_c;
    __shared__ int   s_cnt, s_out, s_n_cur;
    __shared__ uint32_t s_best_slot;

    const int lr  = blockIdx.x;
    const int row = row_off + lr;
    if (row >= M) return;
    if (col_w) col_w += aitvl_exp_off(row, exp_rows, cw_stride);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n_blk   = K / 256;
    const int n_steps = K / 4;
    const size_t pay_b  = (size_t) n_blk * AIT175V_BLOCK_BYTES;
    const size_t slab_b = pay_b + AITVL_SLAB_ROWS * AIT175V_ROW_META_B;
    const int slab = row >> 4;
    const int r_in = row & 15;
    uint8_t  * W_slab = W_base + (size_t) slab * slab_b;
    uint32_t * W_tail = reinterpret_cast<uint32_t *>(W_slab + pay_b);
    __half   * D_row  = reinterpret_cast<__half   *>(W_slab + pay_b + AITVL_SLAB_ROWS * 4u);

    const float g = d_in[row];
    if (g <= 0.0f) {
        if (tid == 0) {
            W_tail[r_in] = 0u;
            D_row[r_in]  = __float2half_rn(0.0f);
        }
        return;
    }

    const float * xr = X + (size_t) row * (size_t) K;
    uint16_t * bp_p  = bp_p_buf + (size_t) lr * (size_t) n_steps * (size_t) M_BEAM;
    uint8_t  * bp_s  = bp_s_buf + (size_t) lr * (size_t) n_steps * (size_t) M_BEAM;
    const float hd   = 0.5f * (float) AIT175V_DELTA * g;

    for (int i = tid; i < M_BEAM; i += BLOCK) {
        st_cur[i] = ((uint32_t) i * STRIDE) & MASK_G;
        co_cur[i] = 0.0f;
    }
    if (tid == 0) s_n_cur = M_BEAM;
    __syncthreads();

    for (int t = 0; t < n_steps; ++t) {
        const int s = (n_steps - 1) - t;
        const int n_cur = s_n_cur;
        const int n_cand = n_cur * T_PER_P;

        float lbase = 1e30f;
        for (int i = tid; i < n_cur; i += BLOCK) lbase = fminf(lbase, co_cur[i]);
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) lbase = fminf(lbase, __shfl_xor_sync(0xFFFFFFFFu, lbase, d));
        if (lane == 0) s_mn[warp] = lbase;
        __syncthreads();
        if (tid == 0) {
            float bc = s_mn[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) bc = fminf(bc, s_mn[w]);
            s_base_c = bc;
        }
        __syncthreads();

        const float y0 = xr[s * 4 + 0], y1 = xr[s * 4 + 1], y2 = xr[s * 4 + 2], y3 = xr[s * 4 + 3];
        const float w0 = col_w ? col_w[s * 4 + 0] : 1.0f;
        const float w1 = col_w ? col_w[s * 4 + 1] : 1.0f;
        const float w2 = col_w ? col_w[s * 4 + 2] : 1.0f;
        const float w3 = col_w ? col_w[s * 4 + 3] : 1.0f;
        const float base_c = s_base_c;

        for (int p = tid; p < n_cur; p += BLOCK) {
            const uint32_t pg_sh = st_cur[p] << 3;
            const float pc = co_cur[p] - base_c;
            float best_c[T_PER_P];
            uint32_t best_st[T_PER_P];
            uint8_t  best_sy[T_PER_P];
            #pragma unroll
            for (int k = 0; k < T_PER_P; ++k) {
                best_c[k]  = 1e30f;
                best_st[k] = 0u;
                best_sy[k] = 0u;
            }
            #pragma unroll
            for (uint32_t sym = 0; sym < 8u; ++sym) {
                const uint32_t st = (pg_sh | sym) & MASK;
                const uint32_t q4 = ait175v_dev_coarse(st);
                const float e0 = fabsf(y0 - ((float) ( q4        & 0xFFu) - AIT175V_COARSE_CTR) * g) - hd;
                const float e1 = fabsf(y1 - ((float) ((q4 >>  8) & 0xFFu) - AIT175V_COARSE_CTR) * g) - hd;
                const float e2 = fabsf(y2 - ((float) ((q4 >> 16) & 0xFFu) - AIT175V_COARSE_CTR) * g) - hd;
                const float e3 = fabsf(y3 - ((float) ((q4 >> 24) & 0xFFu) - AIT175V_COARSE_CTR) * g) - hd;
                const float c  = fmaf(w3 * e3, e3, fmaf(w2 * e2, e2, fmaf(w1 * e1, e1, fmaf(w0 * e0, e0, pc))));
                if (c < best_c[T_PER_P - 1]) {
                    int pos = T_PER_P - 1;
                    while (pos > 0 && c < best_c[pos - 1]) {
                        best_c[pos]  = best_c[pos - 1];
                        best_st[pos] = best_st[pos - 1];
                        best_sy[pos] = best_sy[pos - 1];
                        --pos;
                    }
                    best_c[pos]  = c;
                    best_st[pos] = st & MASK_G;
                    best_sy[pos] = (uint8_t) sym;
                }
            }
            #pragma unroll
            for (int k = 0; k < T_PER_P; ++k) {
                const int idx = p * T_PER_P + k;
                cand_c[idx]  = best_c[k];
                cand_st[idx] = best_st[k];
                cand_p[idx]  = (uint16_t) p;
                cand_b[idx]  = best_sy[k];
            }
        }
        for (int i = tid; i < 4096; i += BLOCK) s_seen[i] = 0u;
        __syncthreads();

        float lmn = 1e30f, lmx = -1e30f;
        for (int i = tid; i < n_cand; i += BLOCK) {
            const float v = cand_c[i];
            lmn = fminf(lmn, v);
            lmx = fmaxf(lmx, v);
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            lmn = fminf(lmn, __shfl_xor_sync(0xFFFFFFFFu, lmn, d));
            lmx = fmaxf(lmx, __shfl_xor_sync(0xFFFFFFFFu, lmx, d));
        }
        if (lane == 0) { s_mn[warp] = lmn; s_mx[warp] = lmx; }
        __syncthreads();
        if (tid == 0) {
            float mn = s_mn[0], mx = s_mx[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) { mn = fminf(mn, s_mn[w]); mx = fmaxf(mx, s_mx[w]); }
            thr_lo = mn;
            thr_hi = mx;
            s_base_c = mn;
        }
        __syncthreads();
        const float mn_all = s_base_c;
        const float mx_all = thr_hi;

        if (n_cand > M_BEAM) {
            for (int it = 0; it < ITERS_THR; ++it) {
                if (tid == 0) s_cnt = 0;
                __syncthreads();
                const float mid = 0.5f * (thr_lo + thr_hi);
                int lc = 0;
                for (int i = tid; i < n_cand; i += BLOCK) lc += (cand_c[i] <= mid);
                #pragma unroll
                for (int d = 16; d > 0; d >>= 1) lc += __shfl_xor_sync(0xFFFFFFFFu, lc, d);
                if (lane == 0 && lc) atomicAdd(&s_cnt, lc);
                __syncthreads();
                if (tid == 0) { if (s_cnt >= M_BEAM) thr_hi = mid; else thr_lo = mid; }
                __syncthreads();
            }
        }
        const float cut1 = thr_hi;
        if (tid == 0) s_out = 0;
        __syncthreads();

        // Emit deduplicated candidates in 4 ascending cost quartiles within [mn_all, cut1]
        // so cheaper paths win 17-bit state collisions.
        for (int band = 0; band < 4; ++band) {
            if (s_out >= M_BEAM) break;
            const float lo_b = mn_all + (cut1 - mn_all) * (0.25f * (float) band);
            const float hi_b = (band == 3) ? cut1 : (mn_all + (cut1 - mn_all) * (0.25f * (float) (band + 1)));
            for (int i = tid; i < n_cand; i += BLOCK) {
                const float cv = cand_c[i];
                const bool in_band = (band == 0) ? (cv <= hi_b) : ((cv > lo_b) && (cv <= hi_b));
                if (in_band) {
                    const uint32_t nst = cand_st[i];
                    const uint32_t mask = 1u << (nst & 31u);
                    if ((atomicOr(&s_seen[nst >> 5], mask) & mask) == 0u) {
                        const int pos = atomicAdd(&s_out, 1);
                        if (pos < M_BEAM) {
                            st_nxt[pos] = nst;
                            co_nxt[pos] = cv;
                            bp_p[(size_t) t * (size_t) M_BEAM + (size_t) pos] = cand_p[i];
                            bp_s[(size_t) t * (size_t) M_BEAM + (size_t) pos] = cand_b[i];
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (s_out < M_BEAM && cut1 < mx_all) {
            const float mid_hi = 0.5f * (cut1 + mx_all);
            for (int band = 0; band < 2; ++band) {
                if (s_out >= M_BEAM) break;
                const float lo_b = (band == 0) ? cut1 : mid_hi;
                const float hi_b = (band == 0) ? mid_hi : mx_all;
                for (int i = tid; i < n_cand; i += BLOCK) {
                    const float cv = cand_c[i];
                    if (cv > lo_b && cv <= hi_b) {
                        const uint32_t nst = cand_st[i];
                        const uint32_t mask = 1u << (nst & 31u);
                        if ((atomicOr(&s_seen[nst >> 5], mask) & mask) == 0u) {
                            const int pos = atomicAdd(&s_out, 1);
                            if (pos < M_BEAM) {
                                st_nxt[pos] = nst;
                                co_nxt[pos] = cv;
                                bp_p[(size_t) t * (size_t) M_BEAM + (size_t) pos] = cand_p[i];
                                bp_s[(size_t) t * (size_t) M_BEAM + (size_t) pos] = cand_b[i];
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
        const int n_next = min(s_out, M_BEAM);
        for (int i = tid; i < n_next; i += BLOCK) {
            st_cur[i] = st_nxt[i];
            co_cur[i] = co_nxt[i];
        }
        if (tid == 0) s_n_cur = n_next;
        __syncthreads();
    }

    if (tid == 0) {
        const int n_fin = s_n_cur;
        int best = 0;
        float bc = co_cur[0];
        for (int i = 1; i < n_fin; ++i) {
            if (co_cur[i] < bc) { bc = co_cur[i]; best = i; }
        }
        s_best_slot = (uint32_t) best;

        int cur = (int) s_best_slot;
        uint32_t cw[6] = { 0, 0, 0, 0, 0, 0 };
        for (int s = 0; s < n_steps; ++s) {
            const int t = (n_steps - 1) - s;
            const int blk = s >> 6, ls = s & 63, bit = ls * 3, wi = bit >> 5, sh = bit & 31;
            const uint32_t sym = (uint32_t) bp_s[(size_t) t * (size_t) M_BEAM + (size_t) cur] & 7u;
            cw[wi] |= (sym << sh);
            if (sh > 29 && wi + 1 < 6) cw[wi + 1] |= (sym >> (32 - sh));
            if (ls == 63) {
                uint32_t * cw_out = reinterpret_cast<uint32_t *>(W_slab + (size_t) blk * AIT175V_BLOCK_BYTES);
                #pragma unroll
                for (int w = 0; w < 6; ++w) { cw_out[w * AITVL_SLAB_ROWS + r_in] = cw[w]; cw[w] = 0u; }
            }
            cur = (int) bp_p[(size_t) t * (size_t) M_BEAM + (size_t) cur];
        }
        const uint32_t tail_v = ((uint32_t) cur * STRIDE) & MASK_G;
        W_tail[r_in] = tail_v;

        double num = 0.0, den = 0.0;
        for (int blk = 0; blk < n_blk; ++blk) {
            uint8_t * bp_out = W_slab + (size_t) blk * AIT175V_BLOCK_BYTES;
            const uint32_t * cw_in = reinterpret_cast<const uint32_t *>(bp_out);
            uint32_t * fw_out = reinterpret_cast<uint32_t *>(bp_out + AIT175V_COARSE_BYTES);
            uint32_t c6[6];
            #pragma unroll
            for (int w = 0; w < 6; ++w) c6[w] = cw_in[w * AITVL_SLAB_ROWS + r_in];
            const uint32_t nxt = (blk + 1 < n_blk)
                ? reinterpret_cast<const uint32_t *>(bp_out + AIT175V_BLOCK_BYTES)[r_in]
                : tail_v;
            uint32_t fw[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
            for (int ls = 0; ls < 64; ++ls) {
                const int bit = ls * 3, wi = bit >> 5, sh = bit & 31;
                const uint32_t lo = c6[wi];
                const uint32_t hi = (wi + 1 < 6) ? c6[wi + 1] : nxt;
                const uint32_t st = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & MASK;
                const uint32_t c4 = ait175v_dev_coarse(st);
                const int m = ls & 7, fi = ls >> 3, base_k = blk * 256 + ls * 4;
                uint32_t fm = 0u;
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const uint32_t cb = (c4 >> (8 * l)) & 0xFFu;
                    const float xval = xr[base_k + l];
                    const float wt = col_w ? col_w[base_k + l] : 1.0f;
                    const int fbit = (xval >= ((float) cb - AIT175V_COARSE_CTR) * g) ? 1 : 0;
                    if (fbit) fm |= (1u << (8 * l));
                    const float qv = (float) (cb + (uint32_t) fbit * AIT175V_DELTA) - AIT175V_CENTRE;
                    num += (double) wt * (double) qv * (double) xval;
                    den += (double) wt * (double) qv * (double) qv;
                }
                fw[fi] |= (fm << m);
            }
            #pragma unroll
            for (int w = 0; w < 8; ++w) fw_out[w * AITVL_SLAB_ROWS + r_in] = fw[w];
        }
        const float df = (den > 1e-18 && num > 0.0) ? (float) (num / den) : g;
        __half dh = __float2half_rn(df);
        const float dfh = __half2float(dh);
        if (!isfinite(dfh) || dfh <= 0.0f) dh = __float2half_rn(g);
        D_row[r_in] = dh;
    }
}

// Zero-seam fast AIT1.75V (L=20) beam encoder: scalar top-4 (0 B stack / 0 B spills),
// touched-only s_seen reset (clears only active candidates instead of all 16 KiB/step),
// and offloads fw[8][16] + FP64 row-scale refit to parallel k_ait175v_fill_fw / k_ait175v_refit_scales.
template <int M_BEAM, int T_PER_P, int ITERS_THR>
static __global__ void __launch_bounds__(256) k_ait175v_enc_beam_fast(
        const float * __restrict__ X,
        const float * __restrict__ col_w,
        const float * __restrict__ d_in,
        uint8_t     * __restrict__ W_base,
        uint16_t    * __restrict__ bp_p_buf,
        uint8_t     * __restrict__ bp_s_buf,
        int M, int K,
        int row_base = 0, int exp_rows = 0, int cw_stride = 0) {
    constexpr int L       = AIT175V_L_BITS;
    constexpr int S       = 1 << (L - 3);
    constexpr uint32_t MASK   = AIT175V_MASK;
    constexpr uint32_t MASK_G = (uint32_t) (S - 1);
    constexpr uint32_t STRIDE = (uint32_t) (S / M_BEAM);
    constexpr int NC      = M_BEAM * T_PER_P;
    constexpr int BLOCK   = 256;
    static_assert(S % M_BEAM == 0, "M_BEAM must divide 131072");
    static_assert(T_PER_P == 4, "specialized for T_PER_P == 4");

    const int row = blockIdx.x;
    if (row >= M) return;
    if (col_w) col_w += aitvl_exp_off(row_base + row, exp_rows, cw_stride);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n_blk   = K / 256;
    const int n_steps = K / 4;
    const size_t pay_b  = (size_t) n_blk * AIT175V_BLOCK_BYTES;
    const size_t slab_b = pay_b + AITVL_SLAB_ROWS * AIT175V_ROW_META_B;
    const int slab = row >> 4, r_in = row & 15;
    uint8_t  * W_slab = W_base + (size_t) slab * slab_b;
    uint32_t * W_tail = reinterpret_cast<uint32_t *>(W_slab + pay_b);
    __half   * D_row  = reinterpret_cast<__half   *>(W_slab + pay_b + AITVL_SLAB_ROWS * 4u);

    const float g = d_in[row];
    if (g <= 0.0f) {
        if (tid == 0) {
            for (int blk = 0; blk < n_blk; ++blk) {
                uint32_t * cw_out = reinterpret_cast<uint32_t *>(W_slab + (size_t) blk * AIT175V_BLOCK_BYTES);
                #pragma unroll
                for (int w = 0; w < 6; ++w) cw_out[w * AITVL_SLAB_ROWS + r_in] = 0u;
            }
            W_tail[r_in] = 0u;
            D_row[r_in]  = __float2half_rn(0.0f);
        }
        return;
    }

    extern __shared__ uint8_t dyn_smem[];
    uint32_t * st_cur  = reinterpret_cast<uint32_t *>(dyn_smem);
    uint32_t * st_nxt  = st_cur + M_BEAM;
    float    * co_cur  = reinterpret_cast<float *>(st_nxt + M_BEAM);
    float    * co_nxt  = co_cur + M_BEAM;
    float    * cand_c  = co_nxt + M_BEAM;
    uint32_t * cand_st = reinterpret_cast<uint32_t *>(cand_c + NC);
    uint32_t * s_seen  = cand_st + NC;
    uint16_t * cand_p  = reinterpret_cast<uint16_t *>(s_seen + 4096);
    uint8_t  * cand_b  = reinterpret_cast<uint8_t *>(cand_p + NC);

    __shared__ float s_mn[8], s_mx[8], thr_lo, thr_hi, s_base_c;
    __shared__ int   s_cnt, s_out, s_n_cur;

    const float * xr = X + (size_t) row * (size_t) K;
    uint16_t * bp_p  = bp_p_buf + (size_t) row * (size_t) n_steps * (size_t) M_BEAM;
    uint8_t  * bp_s  = bp_s_buf + (size_t) row * (size_t) n_steps * (size_t) M_BEAM;
    const float hd   = 0.5f * (float) AIT175V_DELTA * g;

    for (int i = tid; i < 4096; i += BLOCK) s_seen[i] = 0u;
    for (int i = tid; i < M_BEAM; i += BLOCK) {
        st_cur[i] = ((uint32_t) i * STRIDE) & MASK_G;
        co_cur[i] = 0.0f;
    }
    if (tid == 0) { s_n_cur = M_BEAM; s_base_c = 0.0f; }
    __syncthreads();

    for (int t = 0; t < n_steps; ++t) {
        const int s = (n_steps - 1) - t;
        const int n_cur = s_n_cur;
        const int n_cand = n_cur * T_PER_P;

        const float y0 = xr[s * 4 + 0], y1 = xr[s * 4 + 1], y2 = xr[s * 4 + 2], y3 = xr[s * 4 + 3];
        const float w0 = col_w ? col_w[s * 4 + 0] : 1.0f;
        const float w1 = col_w ? col_w[s * 4 + 1] : 1.0f;
        const float w2 = col_w ? col_w[s * 4 + 2] : 1.0f;
        const float w3 = col_w ? col_w[s * 4 + 3] : 1.0f;
        const float base_c = s_base_c;

        for (int p = tid; p < n_cur; p += BLOCK) {
            const uint32_t pg_sh = st_cur[p] << 3;
            const float pc = co_cur[p] - base_c;
            float bc0 = 1e30f, bc1 = 1e30f, bc2 = 1e30f, bc3 = 1e30f;
            uint32_t bs0 = 0u, bs1 = 0u, bs2 = 0u, bs3 = 0u;
            uint8_t  by0 = 0u, by1 = 0u, by2 = 0u, by3 = 0u;
            #pragma unroll
            for (uint32_t sym = 0; sym < 8u; ++sym) {
                const uint32_t st = (pg_sh | sym) & MASK;
                const uint32_t q4 = ait175v_dev_coarse(st);
                const float e0 = fabsf(y0 - ((float) ( q4        & 0xFFu) - AIT175V_COARSE_CTR) * g) - hd;
                const float e1 = fabsf(y1 - ((float) ((q4 >>  8) & 0xFFu) - AIT175V_COARSE_CTR) * g) - hd;
                const float e2 = fabsf(y2 - ((float) ((q4 >> 16) & 0xFFu) - AIT175V_COARSE_CTR) * g) - hd;
                const float e3 = fabsf(y3 - ((float) ((q4 >> 24) & 0xFFu) - AIT175V_COARSE_CTR) * g) - hd;
                const float c  = fmaf(w3 * e3, e3, fmaf(w2 * e2, e2, fmaf(w1 * e1, e1, fmaf(w0 * e0, e0, pc))));
                const uint32_t stg = st & MASK_G;
                if (c < bc3) {
                    if (c < bc0) {
                        bc3 = bc2; bs3 = bs2; by3 = by2;
                        bc2 = bc1; bs2 = bs1; by2 = by1;
                        bc1 = bc0; bs1 = bs0; by1 = by0;
                        bc0 = c;   bs0 = stg; by0 = (uint8_t) sym;
                    } else if (c < bc1) {
                        bc3 = bc2; bs3 = bs2; by3 = by2;
                        bc2 = bc1; bs2 = bs1; by2 = by1;
                        bc1 = c;   bs1 = stg; by1 = (uint8_t) sym;
                    } else if (c < bc2) {
                        bc3 = bc2; bs3 = bs2; by3 = by2;
                        bc2 = c;   bs2 = stg; by2 = (uint8_t) sym;
                    } else {
                        bc3 = c;   bs3 = stg; by3 = (uint8_t) sym;
                    }
                }
            }
            const int idx0 = p * 4;
            cand_c[idx0 + 0] = bc0; cand_st[idx0 + 0] = bs0; cand_p[idx0 + 0] = (uint16_t) p; cand_b[idx0 + 0] = by0;
            cand_c[idx0 + 1] = bc1; cand_st[idx0 + 1] = bs1; cand_p[idx0 + 1] = (uint16_t) p; cand_b[idx0 + 1] = by1;
            cand_c[idx0 + 2] = bc2; cand_st[idx0 + 2] = bs2; cand_p[idx0 + 2] = (uint16_t) p; cand_b[idx0 + 2] = by2;
            cand_c[idx0 + 3] = bc3; cand_st[idx0 + 3] = bs3; cand_p[idx0 + 3] = (uint16_t) p; cand_b[idx0 + 3] = by3;
        }
        __syncthreads();

        float lmn = 1e30f, lmx = -1e30f;
        for (int i = tid; i < n_cand; i += BLOCK) { const float v = cand_c[i]; lmn = fminf(lmn, v); lmx = fmaxf(lmx, v); }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            lmn = fminf(lmn, __shfl_xor_sync(0xFFFFFFFFu, lmn, d));
            lmx = fmaxf(lmx, __shfl_xor_sync(0xFFFFFFFFu, lmx, d));
        }
        if (lane == 0) { s_mn[warp] = lmn; s_mx[warp] = lmx; }
        __syncthreads();
        if (tid == 0) {
            float mn = s_mn[0], mx = s_mx[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) { mn = fminf(mn, s_mn[w]); mx = fmaxf(mx, s_mx[w]); }
            thr_lo = mn; thr_hi = mx; s_base_c = mn;
        }
        __syncthreads();
        const float mn_all = s_base_c;
        const float mx_all = thr_hi;

        if (n_cand > M_BEAM) {
            for (int it = 0; it < ITERS_THR; ++it) {
                if (tid == 0) s_cnt = 0;
                __syncthreads();
                const float mid = 0.5f * (thr_lo + thr_hi);
                int lc = 0;
                for (int i = tid; i < n_cand; i += BLOCK) lc += (cand_c[i] <= mid);
                #pragma unroll
                for (int d = 16; d > 0; d >>= 1) lc += __shfl_xor_sync(0xFFFFFFFFu, lc, d);
                if (lane == 0 && lc) atomicAdd(&s_cnt, lc);
                __syncthreads();
                if (tid == 0) { if (s_cnt >= M_BEAM) thr_hi = mid; else thr_lo = mid; }
                __syncthreads();
            }
        }
        const float cut1 = thr_hi;
        if (tid == 0) s_out = 0;
        __syncthreads();

        for (int band = 0; band < 4; ++band) {
            const int cur_out = s_out;
            __syncthreads();
            if (cur_out >= M_BEAM) break;
            const float lo_b = mn_all + (cut1 - mn_all) * (0.25f * (float) band);
            const float hi_b = (band == 3) ? cut1 : (mn_all + (cut1 - mn_all) * (0.25f * (float) (band + 1)));
            for (int i = tid; i < n_cand; i += BLOCK) {
                const float cv = cand_c[i];
                const bool in_band = (band == 0) ? (cv <= hi_b) : ((cv > lo_b) && (cv <= hi_b));
                if (in_band) {
                    const uint32_t nst = cand_st[i];
                    const uint32_t mask = 1u << (nst & 31u);
                    if ((atomicOr(&s_seen[nst >> 5], mask) & mask) == 0u) {
                        const int pos = atomicAdd(&s_out, 1);
                        if (pos < M_BEAM) {
                            st_nxt[pos] = nst; co_nxt[pos] = cv;
                            bp_p[(size_t) t * (size_t) M_BEAM + (size_t) pos] = cand_p[i];
                            bp_s[(size_t) t * (size_t) M_BEAM + (size_t) pos] = cand_b[i];
                        }
                    }
                }
            }
            __syncthreads();
        }
        const int cur_out_after = s_out;
        __syncthreads();
        if (cur_out_after < M_BEAM && cut1 < mx_all) {
            const float mid_hi = 0.5f * (cut1 + mx_all);
            for (int band = 0; band < 2; ++band) {
                const int cur_out_hi = s_out;
                __syncthreads();
                if (cur_out_hi >= M_BEAM) break;
                const float lo_b = (band == 0) ? cut1 : mid_hi;
                const float hi_b = (band == 0) ? mid_hi : mx_all;
                for (int i = tid; i < n_cand; i += BLOCK) {
                    const float cv = cand_c[i];
                    if (cv > lo_b && cv <= hi_b) {
                        const uint32_t nst = cand_st[i];
                        const uint32_t mask = 1u << (nst & 31u);
                        if ((atomicOr(&s_seen[nst >> 5], mask) & mask) == 0u) {
                            const int pos = atomicAdd(&s_out, 1);
                            if (pos < M_BEAM) {
                                st_nxt[pos] = nst; co_nxt[pos] = cv;
                                bp_p[(size_t) t * (size_t) M_BEAM + (size_t) pos] = cand_p[i];
                                bp_s[(size_t) t * (size_t) M_BEAM + (size_t) pos] = cand_b[i];
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }
        for (int i = tid; i < n_cand; i += BLOCK) {
            s_seen[cand_st[i] >> 5] = 0u;
        }
        const int n_next = min(s_out, M_BEAM);
        for (int i = tid; i < n_next; i += BLOCK) {
            st_cur[i] = st_nxt[i];
            co_cur[i] = co_nxt[i] - mn_all;
        }
        if (tid == 0) { s_n_cur = n_next; s_base_c = 0.0f; }
        __syncthreads();
    }

    if (tid == 0) {
        const int n_fin = s_n_cur;
        int best = 0; float bc = co_cur[0];
        for (int i = 1; i < n_fin; ++i) if (co_cur[i] < bc) { bc = co_cur[i]; best = i; }
        int cur = best;
        uint32_t cw0 = 0u, cw1 = 0u, cw2 = 0u, cw3 = 0u, cw4 = 0u, cw5 = 0u;
        for (int s = 0; s < n_steps; ++s) {
            const int t = (n_steps - 1) - s;
            const int blk = s >> 6, ls = s & 63, bit = ls * 3, wi = bit >> 5, sh = bit & 31;
            const uint32_t sym = (uint32_t) bp_s[(size_t) t * (size_t) M_BEAM + (size_t) cur] & 7u;
            const uint32_t lo_m = sym << sh;
            const uint32_t hi_m = (sh > 29) ? (sym >> (32 - sh)) : 0u;
            if (wi == 0)      { cw0 |= lo_m; cw1 |= hi_m; }
            else if (wi == 1) { cw1 |= lo_m; cw2 |= hi_m; }
            else if (wi == 2) { cw2 |= lo_m; cw3 |= hi_m; }
            else if (wi == 3) { cw3 |= lo_m; cw4 |= hi_m; }
            else if (wi == 4) { cw4 |= lo_m; cw5 |= hi_m; }
            else              { cw5 |= lo_m; }
            if (ls == 63) {
                uint32_t * cw_out = reinterpret_cast<uint32_t *>(W_slab + (size_t) blk * AIT175V_BLOCK_BYTES);
                cw_out[0 * AITVL_SLAB_ROWS + r_in] = cw0; cw0 = 0u;
                cw_out[1 * AITVL_SLAB_ROWS + r_in] = cw1; cw1 = 0u;
                cw_out[2 * AITVL_SLAB_ROWS + r_in] = cw2; cw2 = 0u;
                cw_out[3 * AITVL_SLAB_ROWS + r_in] = cw3; cw3 = 0u;
                cw_out[4 * AITVL_SLAB_ROWS + r_in] = cw4; cw4 = 0u;
                cw_out[5 * AITVL_SLAB_ROWS + r_in] = cw5; cw5 = 0u;
            }
            cur = (int) bp_p[(size_t) t * (size_t) M_BEAM + (size_t) cur];
        }
        W_tail[r_in] = ((uint32_t) cur * STRIDE) & MASK_G;
    }
}

// Pass 3 for AIT1.75V: fill fine-bit planes fw[8][16] across all (row, blk) in parallel.
static __global__ void __launch_bounds__(64) k_ait175v_fill_fw(
        const float * __restrict__ X,
        const float * __restrict__ d_in,
        uint8_t     * __restrict__ W_base,
        int M, int K) {
    const int n_blk = K / 256;
    const int job = blockIdx.x;
    if (job >= M * n_blk) return;
    const int row = job / n_blk;
    const int blk = job % n_blk;
    const float g = d_in[row];
    if (g <= 0.0f) return;

    const int tid = threadIdx.x;
    const size_t pay_b  = (size_t) n_blk * AIT175V_BLOCK_BYTES;
    const size_t slab_b = pay_b + AITVL_SLAB_ROWS * AIT175V_ROW_META_B;
    const int slab = row >> 4, r_in = row & 15;
    uint8_t * W_slab = W_base + (size_t) slab * slab_b;
    uint8_t * bp_out = W_slab + (size_t) blk * AIT175V_BLOCK_BYTES;
    const uint32_t * cw_in = reinterpret_cast<const uint32_t *>(bp_out);
    uint32_t * fw_out = reinterpret_cast<uint32_t *>(bp_out + AIT175V_COARSE_BYTES);
    const uint32_t nxt = (blk + 1 < n_blk)
        ? reinterpret_cast<const uint32_t *>(bp_out + AIT175V_BLOCK_BYTES)[r_in]
        : reinterpret_cast<const uint32_t *>(W_slab + pay_b)[r_in];

    __shared__ uint32_t s_fm[64];
    const int bit = tid * 3, wi = bit >> 5, sh = bit & 31;
    const uint32_t lo = cw_in[wi * AITVL_SLAB_ROWS + r_in];
    const uint32_t hi = (wi + 1 < 6) ? cw_in[(wi + 1) * AITVL_SLAB_ROWS + r_in] : nxt;
    const uint32_t st = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT175V_MASK;
    const uint32_t c4 = ait175v_dev_coarse(st);
    const float * xr = X + (size_t) row * (size_t) K + (size_t) blk * 256u + (size_t) tid * 4u;
    uint32_t fm = 0u;
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const uint32_t cb = (c4 >> (8 * l)) & 0xFFu;
        if (xr[l] >= ((float) cb - AIT175V_COARSE_CTR) * g) fm |= (1u << (8 * l));
    }
    s_fm[tid] = fm;
    __syncthreads();
    if (tid < 8) {
        uint32_t fw = 0u;
        #pragma unroll
        for (int m = 0; m < 8; ++m) fw |= (s_fm[tid * 8 + m] << m);
        fw_out[tid * AITVL_SLAB_ROWS + r_in] = fw;
    }
}

// Pass 4 for AIT1.75V: parallel double-precision weighted FP16 row-scale refit (1 CTA per row).
static __global__ void __launch_bounds__(256) k_ait175v_refit_scales(
        const float * __restrict__ X,
        const float * __restrict__ col_w,
        const float * __restrict__ d_in,
        uint8_t     * __restrict__ W_base,
        int M, int K,
        int row_base = 0, int exp_rows = 0, int cw_stride = 0) {
    const int row = blockIdx.x;
    if (row >= M) return;
    if (col_w) col_w += aitvl_exp_off(row_base + row, exp_rows, cw_stride);
    const float g = d_in[row];
    if (g <= 0.0f) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n_blk = K / 256;
    const int n_steps = K / 4;
    const size_t pay_b  = (size_t) n_blk * AIT175V_BLOCK_BYTES;
    const size_t slab_b = pay_b + AITVL_SLAB_ROWS * AIT175V_ROW_META_B;
    const int slab = row >> 4, r_in = row & 15;
    uint8_t * W_slab = W_base + (size_t) slab * slab_b;
    const uint32_t tail_v = reinterpret_cast<const uint32_t *>(W_slab + pay_b)[r_in];
    __half * D_row = reinterpret_cast<__half *>(W_slab + pay_b + AITVL_SLAB_ROWS * 4u);
    const float * xr = X + (size_t) row * (size_t) K;

    double lnum = 0.0, lden = 0.0;
    for (int s = tid; s < n_steps; s += 256) {
        const int blk = s >> 6, ls = s & 63, bit = ls * 3, wi = bit >> 5, sh = bit & 31;
        const uint8_t * bp_out = W_slab + (size_t) blk * AIT175V_BLOCK_BYTES;
        const uint32_t * cw_in = reinterpret_cast<const uint32_t *>(bp_out);
        const uint32_t * fw_in = reinterpret_cast<const uint32_t *>(bp_out + AIT175V_COARSE_BYTES);
        const uint32_t nxt = (blk + 1 < n_blk)
            ? reinterpret_cast<const uint32_t *>(bp_out + AIT175V_BLOCK_BYTES)[r_in]
            : tail_v;
        const uint32_t lo = cw_in[wi * AITVL_SLAB_ROWS + r_in];
        const uint32_t hi = (wi + 1 < 6) ? cw_in[(wi + 1) * AITVL_SLAB_ROWS + r_in] : nxt;
        const uint32_t st = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & AIT175V_MASK;
        const uint32_t c4 = ait175v_dev_coarse(st);
        const uint32_t f4 = (fw_in[(ls >> 3) * AITVL_SLAB_ROWS + r_in] >> (ls & 7)) & 0x01010101u;
        const uint32_t q4 = c4 + f4 * AIT175V_DELTA;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            const double qv = (double) ((q4 >> (8 * l)) & 0xFFu) - (double) AIT175V_CENTRE;
            const double wt = col_w ? (double) col_w[s * 4 + l] : 1.0;
            lnum += wt * qv * (double) xr[s * 4 + l];
            lden += wt * qv * qv;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lnum += __shfl_xor_sync(0xFFFFFFFFu, lnum, off);
        lden += __shfl_xor_sync(0xFFFFFFFFu, lden, off);
    }
    __shared__ double s_n[8], s_d[8];
    if (lane == 0) { s_n[warp] = lnum; s_d[warp] = lden; }
    __syncthreads();
    if (tid == 0) {
        double num = 0.0, den = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { num += s_n[w]; den += s_d[w]; }
        const float df = (den > 1e-18 && num > 0.0) ? (float) (num / den) : g;
        __half dh = __float2half_rn(df);
        const float dfh = __half2float(dh);
        if (!isfinite(dfh) || dfh <= 0.0f) dh = __float2half_rn(g);
        D_row[r_in] = dh;
    }
}

// Wide exact-dedup beam encoder for AIT1.75V (L=20, M_BEAM=4096 or 8192, packed uint16_t bp = (p<<3)|sym).
// Uses per-row global uint64_t g_best[131072] atomicMin so every 17-bit state collision keeps the strictly
// cheapest (parent, sym) with ZERO per-parent pruning (all 8 symbols evaluated per live parent).
// SMEM: only 16 KiB exact s_seen[4096] bitset + reduction scalars -> high occupancy on sm_86, 0 B spills.
template <int M_BEAM, int ITERS_THR>
static __global__ void __launch_bounds__(256) k_ait175v_enc_beam_wide(
        const float * __restrict__ X,
        const float * __restrict__ col_w,
        const float * __restrict__ d_in,
        uint8_t     * __restrict__ W_base,
        uint16_t    * __restrict__ bp_ps_buf,   // [nr, n_steps, M_BEAM] packed (p << 3) | sym
        uint8_t     * __restrict__ scratch_buf, // [nr, SCRATCH_BYTES_PER_ROW]
        int M, int K, int row_off,
        int exp_rows = 0, int cw_stride = 0) {
    constexpr int L       = AIT175V_L_BITS;
    constexpr int S       = 1 << (L - 3); // 131,072
    constexpr int MAX_C   = M_BEAM * 8;   // 32,768 or 65,536
    constexpr uint32_t MASK   = AIT175V_MASK;
    constexpr uint32_t MASK_G = (uint32_t) (S - 1);
    constexpr uint32_t STRIDE = (uint32_t) (S / M_BEAM);
    constexpr int BLOCK   = 256;
    static_assert(M_BEAM == 4096 || M_BEAM == 8192, "M_BEAM must fit (p << 3) | sym in uint16_t");

    // Per-row scratch layout (all 8-byte aligned)
    constexpr size_t OFF_BEST    = 0u;
    constexpr size_t OFF_ST_A    = OFF_BEST    + (size_t) S      * sizeof(unsigned long long);
    constexpr size_t OFF_ST_B    = OFF_ST_A    + (size_t) M_BEAM * sizeof(uint32_t);
    constexpr size_t OFF_CO_A    = OFF_ST_B    + (size_t) M_BEAM * sizeof(uint32_t);
    constexpr size_t OFF_CO_B    = OFF_CO_A    + (size_t) M_BEAM * sizeof(float);
    constexpr size_t OFF_CAND_C  = OFF_CO_B    + (size_t) M_BEAM * sizeof(float);
    constexpr size_t OFF_CAND_ST = OFF_CAND_C  + (size_t) MAX_C  * sizeof(float);
    constexpr size_t OFF_CAND_PS = OFF_CAND_ST + (size_t) MAX_C  * sizeof(uint32_t);
    constexpr size_t ROW_BYTES   = (OFF_CAND_PS + (size_t) MAX_C * sizeof(uint16_t) + 15u) & ~size_t(15u);

    __shared__ uint32_t s_seen[4096];
    __shared__ float s_mn[8], s_mx[8], thr_lo, thr_hi, s_base_c;
    __shared__ int   s_cnt, s_out, s_n_cur, s_n_cand;
    __shared__ uint32_t s_best_slot;

    const int lr  = blockIdx.x;
    const int row = row_off + lr;
    if (row >= M) return;
    if (col_w) col_w += aitvl_exp_off(row, exp_rows, cw_stride);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int n_blk   = K / 256;
    const int n_steps = K / 4;
    const size_t pay_b  = (size_t) n_blk * AIT175V_BLOCK_BYTES;
    const size_t slab_b = pay_b + AITVL_SLAB_ROWS * AIT175V_ROW_META_B;
    const int slab = row >> 4;
    const int r_in = row & 15;
    uint8_t  * W_slab = W_base + (size_t) slab * slab_b;
    uint32_t * W_tail = reinterpret_cast<uint32_t *>(W_slab + pay_b);
    __half   * D_row  = reinterpret_cast<__half   *>(W_slab + pay_b + AITVL_SLAB_ROWS * 4u);

    const float g = d_in[row];
    if (g <= 0.0f) {
        if (tid == 0) { W_tail[r_in] = 0u; D_row[r_in] = __float2half_rn(0.0f); }
        return;
    }

    uint8_t * rb = scratch_buf + (size_t) lr * ROW_BYTES;
    unsigned long long * g_best = reinterpret_cast<unsigned long long *>(rb + OFF_BEST);
    uint32_t * st_a    = reinterpret_cast<uint32_t *>(rb + OFF_ST_A);
    uint32_t * st_b    = reinterpret_cast<uint32_t *>(rb + OFF_ST_B);
    float    * co_a    = reinterpret_cast<float    *>(rb + OFF_CO_A);
    float    * co_b    = reinterpret_cast<float    *>(rb + OFF_CO_B);
    float    * cand_c  = reinterpret_cast<float    *>(rb + OFF_CAND_C);
    uint32_t * cand_st = reinterpret_cast<uint32_t *>(rb + OFF_CAND_ST);
    uint16_t * cand_ps = reinterpret_cast<uint16_t *>(rb + OFF_CAND_PS);
    uint16_t * bp_ps   = bp_ps_buf + (size_t) lr * (size_t) n_steps * (size_t) M_BEAM;

    const float * xr = X + (size_t) row * (size_t) K;
    const float hd   = 0.5f * (float) AIT175V_DELTA * g;

    for (int i = tid; i < S; i += BLOCK) g_best[i] = 0xFFFFFFFFFFFFFFFFULL;
    for (int i = tid; i < 4096; i += BLOCK) s_seen[i] = 0u;
    for (int i = tid; i < M_BEAM; i += BLOCK) {
        st_a[i] = ((uint32_t) i * STRIDE) & MASK_G;
        co_a[i] = 0.0f;
    }
    if (tid == 0) s_n_cur = M_BEAM;
    __syncthreads();

    uint32_t * st_cur = st_a, * st_nxt = st_b;
    float    * co_cur = co_a, * co_nxt = co_b;

    for (int t = 0; t < n_steps; ++t) {
        const int s = (n_steps - 1) - t;
        const int n_cur = s_n_cur;

        float lbase = 1e30f;
        for (int i = tid; i < n_cur; i += BLOCK) lbase = fminf(lbase, co_cur[i]);
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) lbase = fminf(lbase, __shfl_xor_sync(0xFFFFFFFFu, lbase, d));
        if (lane == 0) s_mn[warp] = lbase;
        __syncthreads();
        if (tid == 0) {
            float bc = s_mn[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) bc = fminf(bc, s_mn[w]);
            s_base_c = bc;
            s_n_cand = 0;
        }
        __syncthreads();

        const float y0 = xr[s * 4 + 0], y1 = xr[s * 4 + 1], y2 = xr[s * 4 + 2], y3 = xr[s * 4 + 3];
        const float w0 = col_w ? col_w[s * 4 + 0] : 1.0f;
        const float w1 = col_w ? col_w[s * 4 + 1] : 1.0f;
        const float w2 = col_w ? col_w[s * 4 + 2] : 1.0f;
        const float w3 = col_w ? col_w[s * 4 + 3] : 1.0f;
        const float base_c = s_base_c;

        // Step A: Expand all live parents x 8 symbols with exact uint64_t atomicMin dedup on 17-bit state.
        for (int p = tid; p < n_cur; p += BLOCK) {
            const uint32_t pg_sh = st_cur[p] << 3;
            const float pc = co_cur[p] - base_c;
            const uint32_t p_sh = (uint32_t) p << 3;
            #pragma unroll
            for (uint32_t sym = 0; sym < 8u; ++sym) {
                const uint32_t st  = (pg_sh | sym) & MASK;
                const uint32_t nst = st & MASK_G;
                const uint32_t q4  = ait175v_dev_coarse(st);
                const float e0 = fabsf(y0 - ((float) ( q4        & 0xFFu) - AIT175V_COARSE_CTR) * g) - hd;
                const float e1 = fabsf(y1 - ((float) ((q4 >>  8) & 0xFFu) - AIT175V_COARSE_CTR) * g) - hd;
                const float e2 = fabsf(y2 - ((float) ((q4 >> 16) & 0xFFu) - AIT175V_COARSE_CTR) * g) - hd;
                const float e3 = fabsf(y3 - ((float) ((q4 >> 24) & 0xFFu) - AIT175V_COARSE_CTR) * g) - hd;
                float c = fmaf(w3 * e3, e3, fmaf(w2 * e2, e2, fmaf(w1 * e1, e1, fmaf(w0 * e0, e0, pc))));
                c = (c <= 0.0f) ? 0.0f : fminf(c, 1e30f);
                const unsigned long long key = ((unsigned long long) __float_as_uint(c) << 32) | (unsigned long long) (p_sh | sym);
                const uint32_t widx = nst >> 5;
                const uint32_t bit  = 1u << (nst & 31u);
                atomicMin(&g_best[nst], key);
                if ((s_seen[widx] & bit) == 0u) atomicOr(&s_seen[widx], bit);
            }
        }
        __syncthreads();

        // Step B: Gather unique states AND reset g_best/s_seen in the same pass (zero memset!).
        for (int w = tid; w < 4096; w += BLOCK) {
            uint32_t m = s_seen[w];
            if (!m) continue;
            s_seen[w] = 0u;
            const int cnt = __popc(m);
            int pos = atomicAdd(&s_n_cand, cnt);
            const uint32_t base_st = (uint32_t) w << 5;
            while (m) {
                const int b = __ffs(m) - 1;
                m &= (m - 1u);
                const uint32_t nst = base_st | (uint32_t) b;
                const unsigned long long key = g_best[nst];
                g_best[nst] = 0xFFFFFFFFFFFFFFFFULL;
                cand_c[pos]  = __uint_as_float((uint32_t) (key >> 32));
                cand_st[pos] = nst;
                cand_ps[pos] = (uint16_t) (key & 0xFFFFu);
                ++pos;
            }
        }
        __syncthreads();
        const int n_cand = s_n_cand;

        // Step C: Exact threshold selection of top M_BEAM unique states.
        float lmn = 1e30f, lmx = -1e30f;
        for (int i = tid; i < n_cand; i += BLOCK) {
            const float v = cand_c[i];
            lmn = fminf(lmn, v);
            lmx = fmaxf(lmx, v);
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            lmn = fminf(lmn, __shfl_xor_sync(0xFFFFFFFFu, lmn, d));
            lmx = fmaxf(lmx, __shfl_xor_sync(0xFFFFFFFFu, lmx, d));
        }
        if (lane == 0) { s_mn[warp] = lmn; s_mx[warp] = lmx; }
        __syncthreads();
        if (tid == 0) {
            float mn = s_mn[0], mx = s_mx[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) { mn = fminf(mn, s_mn[w]); mx = fmaxf(mx, s_mx[w]); }
            thr_lo = mn;
            thr_hi = mx;
        }
        __syncthreads();
        if (n_cand > M_BEAM) {
            for (int it = 0; it < ITERS_THR; ++it) {
                if (tid == 0) s_cnt = 0;
                __syncthreads();
                const float mid = 0.5f * (thr_lo + thr_hi);
                int lc = 0;
                for (int i = tid; i < n_cand; i += BLOCK) lc += (cand_c[i] <= mid);
                #pragma unroll
                for (int d = 16; d > 0; d >>= 1) lc += __shfl_xor_sync(0xFFFFFFFFu, lc, d);
                if (lane == 0 && lc) atomicAdd(&s_cnt, lc);
                __syncthreads();
                if (tid == 0) { if (s_cnt >= M_BEAM) thr_hi = mid; else thr_lo = mid; }
                __syncthreads();
            }
        }
        if (tid == 0) s_out = 0;
        __syncthreads();
        const float cut = thr_hi;
        uint16_t * bpr = bp_ps + (size_t) t * (size_t) M_BEAM;
        for (int i = tid; i < n_cand; i += BLOCK) {
            const float cv = cand_c[i];
            if (cv < cut) {
                const int pos = atomicAdd(&s_out, 1);
                if (pos < M_BEAM) {
                    st_nxt[pos] = cand_st[i];
                    co_nxt[pos] = cv;
                    bpr[pos]    = cand_ps[i];
                }
            }
        }
        __syncthreads();
        if (s_out < M_BEAM) {
            for (int i = tid; i < n_cand; i += BLOCK) {
                const float cv = cand_c[i];
                if (cv == cut) {
                    const int pos = atomicAdd(&s_out, 1);
                    if (pos < M_BEAM) {
                        st_nxt[pos] = cand_st[i];
                        co_nxt[pos] = cv;
                        bpr[pos]    = cand_ps[i];
                    }
                }
            }
            __syncthreads();
        }
        const int n_next = min(s_out, M_BEAM);
        if (tid == 0) s_n_cur = n_next;
        uint32_t * ts = st_cur; st_cur = st_nxt; st_nxt = ts;
        float    * tc = co_cur; co_cur = co_nxt; co_nxt = tc;
        __syncthreads();
    }

    if (tid == 0) {
        const int n_fin = s_n_cur;
        int best = 0;
        float bc = co_cur[0];
        for (int i = 1; i < n_fin; ++i) {
            if (co_cur[i] < bc) { bc = co_cur[i]; best = i; }
        }
        s_best_slot = (uint32_t) best;

        int cur = (int) s_best_slot;
        uint32_t cw[6] = { 0, 0, 0, 0, 0, 0 };
        for (int s = 0; s < n_steps; ++s) {
            const int t = (n_steps - 1) - s;
            const uint32_t ps  = (uint32_t) bp_ps[(size_t) t * (size_t) M_BEAM + (size_t) cur];
            const uint32_t sym = ps & 7u;
            const int blk = s >> 6, ls = s & 63, bit = ls * 3, wi = bit >> 5, sh = bit & 31;
            cw[wi] |= (sym << sh);
            if (sh > 29 && wi + 1 < 6) cw[wi + 1] |= (sym >> (32 - sh));
            if (ls == 63) {
                uint32_t * cw_out = reinterpret_cast<uint32_t *>(W_slab + (size_t) blk * AIT175V_BLOCK_BYTES);
                #pragma unroll
                for (int w = 0; w < 6; ++w) { cw_out[w * AITVL_SLAB_ROWS + r_in] = cw[w]; cw[w] = 0u; }
            }
            cur = (int) (ps >> 3);
        }
        const uint32_t tail_v = ((uint32_t) cur * STRIDE) & MASK_G;
        W_tail[r_in] = tail_v;

        double num = 0.0, den = 0.0;
        for (int blk = 0; blk < n_blk; ++blk) {
            uint8_t * bp_out = W_slab + (size_t) blk * AIT175V_BLOCK_BYTES;
            const uint32_t * cw_in = reinterpret_cast<const uint32_t *>(bp_out);
            uint32_t * fw_out = reinterpret_cast<uint32_t *>(bp_out + AIT175V_COARSE_BYTES);
            uint32_t c6[6];
            #pragma unroll
            for (int w = 0; w < 6; ++w) c6[w] = cw_in[w * AITVL_SLAB_ROWS + r_in];
            const uint32_t nxt = (blk + 1 < n_blk)
                ? reinterpret_cast<const uint32_t *>(bp_out + AIT175V_BLOCK_BYTES)[r_in]
                : tail_v;
            uint32_t fw[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
            for (int ls = 0; ls < 64; ++ls) {
                const int bit = ls * 3, wi = bit >> 5, sh = bit & 31;
                const uint32_t lo = c6[wi];
                const uint32_t hi = (wi + 1 < 6) ? c6[wi + 1] : nxt;
                const uint32_t st = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & MASK;
                const uint32_t c4 = ait175v_dev_coarse(st);
                const int m = ls & 7, fi = ls >> 3, base_k = blk * 256 + ls * 4;
                uint32_t fm = 0u;
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const uint32_t cb = (c4 >> (8 * l)) & 0xFFu;
                    const float xval = xr[base_k + l];
                    const float wt = col_w ? col_w[base_k + l] : 1.0f;
                    const int fbit = (xval >= ((float) cb - AIT175V_COARSE_CTR) * g) ? 1 : 0;
                    if (fbit) fm |= (1u << (8 * l));
                    const float qv = (float) (cb + (uint32_t) fbit * AIT175V_DELTA) - AIT175V_CENTRE;
                    num += (double) wt * (double) qv * (double) xval;
                    den += (double) wt * (double) qv * (double) qv;
                }
                fw[fi] |= (fm << m);
            }
            #pragma unroll
            for (int w = 0; w < 8; ++w) fw_out[w * AITVL_SLAB_ROWS + r_in] = fw[w];
        }
        const float df = (den > 1e-18 && num > 0.0) ? (float) (num / den) : g;
        __half dh = __float2half_rn(df);
        const float dfh = __half2float(dh);
        if (!isfinite(dfh) || dfh <= 0.0f) dh = __float2half_rn(g);
        D_row[r_in] = dh;
    }
}

static size_t ait175v_wide_scratch_bytes(int m_beam) {
    constexpr size_t S = 1u << (AIT175V_L_BITS - 3);
    const size_t max_c = (size_t) m_beam * 8u;
    const size_t bytes = (size_t) S * sizeof(unsigned long long)
                       + (size_t) m_beam * (2u * sizeof(uint32_t) + 2u * sizeof(float))
                       + max_c * (sizeof(float) + sizeof(uint32_t) + sizeof(uint16_t));
    return (bytes + 15u) & ~size_t(15u);
}

static size_t ait175v_beam_smem_bytes(int m_beam) {
    constexpr int T_PER_P = 4;
    const int nc = m_beam * T_PER_P;
    return (size_t) m_beam * 16u + (size_t) nc * 8u + 4096u * 4u + (size_t) nc * 3u;
}

static int ait175v_resolve_beam_width() {
    if (const char * eb = std::getenv("AMP_AIT175V_BEAM")) {
        const int v = std::atoi(eb);
        if (v > 0 && v <= 256) return 256;
        if (v >= 8192) return 8192;
        if (v >= 4096) return 4096;
        if (v >= 1024) return 1024;
        if (v >= 512)  return 512;
    }
    return 1024;
}

static bool ait175v_use_exact_viterbi() {
    const char * e = std::getenv("AMP_AIT175V_EXACT");
    return e && e[0] != '\0' && std::atoi(e) != 0;
}

static size_t aitvl_bp_bytes_per_row(ggml_type type, int64_t K) {
    if (type == GGML_TYPE_AIT2V) {
        return (size_t) (K / 4) * 256u * 3u;
    } else if (type == GGML_TYPE_AIT25V || type == GGML_TYPE_AIT35V) {
        const int R = ggml_aitvl_ring_k(K);
        return (size_t) (K / R) * (size_t) (R / 2) * 2048u;
    } else if (type == GGML_TYPE_AIT3V) {
        const int R = ggml_aitvl_ring_k(K);
        return (size_t) (K / R) * (size_t) (R / 4) * 256u * 3u;
    } else if (type == GGML_TYPE_AIT25V2 || type == GGML_TYPE_AIT3V2 || type == GGML_TYPE_AIT35V2) {
        static_assert((AIT25V2_L_BITS - 5) == 15 && (AIT3V2_L_BITS - 6) == 15 && (AIT35V2_L_BITS - 7) == 15,
                      "v2 trellis state count S mismatch");
        const int R = ggml_aitvl_ring_k(K);
        constexpr size_t S = 1u << 15; // 32768
        const size_t bp_per_job = (size_t) (R / 2) * S;
        const size_t cost_per_job = 2u * S * sizeof(half);
        // Exact per-row DP cost + backpointer footprint (1 active block per row; multi-block launch chunks via max_jobs).
        return bp_per_job + cost_per_job;
    } else if (type == GGML_TYPE_AIT175V) {
        if (ait175v_use_exact_viterbi()) {
            constexpr size_t S = 1u << (AIT175V_L_BITS - 3);
            return (size_t) (K / 4) * S + 2u * S * sizeof(float);
        }
        const int m_beam = ait175v_resolve_beam_width();
        if (m_beam >= 4096) {
            return (size_t) (K / 4) * (size_t) m_beam * sizeof(uint16_t) + ait175v_wide_scratch_bytes(m_beam);
        }
        return (size_t) (K / 4) * (size_t) m_beam * 3u;
    }
    return 0u;
}

static __global__ void __launch_bounds__(256) k_ait175v_enc_lin(
        const float * __restrict__ X,
        const float * __restrict__ col_w,
        const float * __restrict__ d_in,
        uint8_t * __restrict__ W_base,
        uint8_t * __restrict__ bp_buf,
        float * __restrict__ dp_buf,
        int M, int K, int row_off,
        int exp_rows = 0, int cw_stride = 0) {
    constexpr int L = AIT175V_L_BITS;
    constexpr int S = 1 << (L - 3); // 131,072
    constexpr uint32_t MASK = AIT175V_MASK;
    constexpr int NT = 256;

    const int lr  = blockIdx.x;
    const int row = row_off + lr;
    if (row >= M) return;
    if (col_w) col_w += aitvl_exp_off(row, exp_rows, cw_stride);
    const int tid = threadIdx.x;
    const int n_blk   = K / 256;
    const int n_steps = K / 4;
    const size_t pay_b  = (size_t) n_blk * AIT175V_BLOCK_BYTES;
    const size_t slab_b = pay_b + AITVL_SLAB_ROWS * AIT175V_ROW_META_B;
    const int slab = row >> 4;
    const int r_in = row & 15;
    uint8_t  * W_slab = W_base + (size_t) slab * slab_b;
    uint32_t * W_tail = reinterpret_cast<uint32_t *>(W_slab + pay_b);
    __half   * D_row  = reinterpret_cast<__half   *>(W_slab + pay_b + AITVL_SLAB_ROWS * 4u);

    const float g = d_in[row];
    if (g <= 0.0f) {
        if (tid == 0) {
            W_tail[r_in] = 0u;
            D_row[r_in]  = __float2half_rn(0.0f);
        }
        return;
    }

    const float * xr = X + (size_t) row * (size_t) K;
    uint8_t * bp = bp_buf + (size_t) lr * (size_t) n_steps * (size_t) S;
    float * f_a = dp_buf + (size_t) lr * 2u * (size_t) S;
    float * f_b = f_a + S;
    const float hd = 0.5f * (float) AIT175V_DELTA * g;

    for (int i = tid; i < S; i += NT) f_a[i] = 0.0f;
    __syncthreads();

    for (int t = 0; t < n_steps; ++t) {
        const int s = (n_steps - 1) - t;
        const float y0 = xr[s * 4 + 0], y1 = xr[s * 4 + 1], y2 = xr[s * 4 + 2], y3 = xr[s * 4 + 3];
        const float w0 = col_w ? col_w[s * 4 + 0] : 1.0f;
        const float w1 = col_w ? col_w[s * 4 + 1] : 1.0f;
        const float w2 = col_w ? col_w[s * 4 + 2] : 1.0f;
        const float w3 = col_w ? col_w[s * 4 + 3] : 1.0f;
        uint8_t * bpr = bp + (size_t) s * (size_t) S;
        const float * src = (t & 1) ? f_b : f_a;
        float * dst = (t & 1) ? f_a : f_b;
        for (int d = tid; d < S; d += NT) {
            float best = 1e30f;
            uint8_t bh = 0;
            #pragma unroll
            for (int h = 0; h < 8; ++h) {
                const uint32_t st = (((uint32_t) h << (L - 3)) | (uint32_t) d) & MASK;
                const uint32_t q4 = ait175v_dev_coarse(st);
                const float e0 = fabsf(y0 - ((float) ( q4        & 0xFFu) - AIT175V_COARSE_CTR) * g) - hd;
                const float e1 = fabsf(y1 - ((float) ((q4 >>  8) & 0xFFu) - AIT175V_COARSE_CTR) * g) - hd;
                const float e2 = fabsf(y2 - ((float) ((q4 >> 16) & 0xFFu) - AIT175V_COARSE_CTR) * g) - hd;
                const float e3 = fabsf(y3 - ((float) ((q4 >> 24) & 0xFFu) - AIT175V_COARSE_CTR) * g) - hd;
                const float c = src[st >> 3] + w0 * e0 * e0 + w1 * e1 * e1 + w2 * e2 * e2 + w3 * e3 * e3;
                if (c < best) { best = c; bh = (uint8_t) h; }
            }
            dst[d] = best;
            bpr[d] = bh;
        }
        __syncthreads();
    }

    __shared__ uint32_t s_best_d;
    {
        const float * fin = (n_steps & 1) ? f_b : f_a;
        float lmin = 1e30f;
        int lid = 0;
        for (int i = tid; i < S; i += NT) {
            const float v = fin[i];
            if (v < lmin) { lmin = v; lid = i; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, lmin, off);
            const int   oi = __shfl_xor_sync(0xFFFFFFFFu, lid, off);
            if (ov < lmin) { lmin = ov; lid = oi; }
        }
        __shared__ float s_wm[8];
        __shared__ int   s_wi[8];
        if ((tid & 31) == 0) { s_wm[tid >> 5] = lmin; s_wi[tid >> 5] = lid; }
        __syncthreads();
        if (tid == 0) {
            float bm = s_wm[0];
            int   bi = s_wi[0];
            for (int w = 1; w < 8; ++w) {
                if (s_wm[w] < bm) { bm = s_wm[w]; bi = s_wi[w]; }
            }
            s_best_d = (uint32_t) bi;
        }
        __syncthreads();
    }

    if (tid == 0) {
        uint32_t d = s_best_d;
        uint32_t cw[6] = { 0, 0, 0, 0, 0, 0 };
        for (int s = 0; s < n_steps; ++s) {
            const int blk = s >> 6, ls = s & 63, bit = ls * 3, wi = bit >> 5, sh = bit & 31;
            const uint32_t sym = d & 7u;
            cw[wi] |= (sym << sh);
            if (sh > 29 && wi + 1 < 6) cw[wi + 1] |= (sym >> (32 - sh));
            if (ls == 63) {
                uint32_t * cw_out = reinterpret_cast<uint32_t *>(W_slab + (size_t) blk * AIT175V_BLOCK_BYTES);
                #pragma unroll
                for (int w = 0; w < 6; ++w) { cw_out[w * AITVL_SLAB_ROWS + r_in] = cw[w]; cw[w] = 0u; }
            }
            const uint32_t h = (uint32_t) bp[(size_t) s * (size_t) S + d];
            d = (((h << (L - 3)) | d) & MASK) >> 3;
        }
        const uint32_t tail_v = d & ((1u << (L - 3)) - 1u);
        W_tail[r_in] = tail_v;

        double num = 0.0, den = 0.0;
        for (int blk = 0; blk < n_blk; ++blk) {
            uint8_t * bp_out = W_slab + (size_t) blk * AIT175V_BLOCK_BYTES;
            const uint32_t * cw_in = reinterpret_cast<const uint32_t *>(bp_out);
            uint32_t * fw_out = reinterpret_cast<uint32_t *>(bp_out + AIT175V_COARSE_BYTES);
            uint32_t c6[6];
            #pragma unroll
            for (int w = 0; w < 6; ++w) c6[w] = cw_in[w * AITVL_SLAB_ROWS + r_in];
            const uint32_t nxt = (blk + 1 < n_blk)
                ? reinterpret_cast<const uint32_t *>(bp_out + AIT175V_BLOCK_BYTES)[r_in]
                : tail_v;
            uint32_t fw[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
            for (int ls = 0; ls < 64; ++ls) {
                const int bit = ls * 3, wi = bit >> 5, sh = bit & 31;
                const uint32_t lo = c6[wi];
                const uint32_t hi = (wi + 1 < 6) ? c6[wi + 1] : nxt;
                const uint32_t st = ((sh == 0) ? lo : ((lo >> sh) | (hi << (32 - sh)))) & MASK;
                const uint32_t c4 = ait175v_dev_coarse(st);
                const int m = ls & 7, fi = ls >> 3, base_k = blk * 256 + ls * 4;
                uint32_t fm = 0u;
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
                    const uint32_t cb = (c4 >> (8 * l)) & 0xFFu;
                    const float xval = xr[base_k + l];
                    const float wt = col_w ? col_w[base_k + l] : 1.0f;
                    const int fbit = (xval >= ((float) cb - AIT175V_COARSE_CTR) * g) ? 1 : 0;
                    if (fbit) fm |= (1u << (8 * l));
                    const float qv = (float) (cb + (uint32_t) fbit * AIT175V_DELTA) - AIT175V_CENTRE;
                    num += (double) wt * (double) qv * (double) xval;
                    den += (double) wt * (double) qv * (double) qv;
                }
                fw[fi] |= (fm << m);
            }
            #pragma unroll
            for (int w = 0; w < 8; ++w) fw_out[w * AITVL_SLAB_ROWS + r_in] = fw[w];
        }
        const float df = (den > 1e-18 && num > 0.0) ? (float) (num / den) : g;
        __half dh = __float2half_rn(df);
        const float dfh = __half2float(dh);
        if (!isfinite(dfh) || dfh <= 0.0f) dh = __float2half_rn(g);
        D_row[r_in] = dh;
    }
}

struct AitvlArenaSlot {
    void * ptr = nullptr;
    size_t cap = 0;
};

static inline void aitvl_safe_cuda_free(void * p) {
    if (!p) return;
    cudaError_t e = cudaFree(p);
    if (e != cudaSuccess && e != cudaErrorCudartUnloading) {
        (void) cudaGetLastError();
    }
}

static inline size_t aitvl_align256(size_t v) {
    return (v + 255u) & ~size_t(255u);
}

static inline bool aitvl_sync_stream(cudaStream_t stream, bool legacy_sync, AitvlEncCtxStats * stats) {
    cudaError_t e = legacy_sync ? cudaDeviceSynchronize() : cudaStreamSynchronize(stream);
    if (stats) stats->sync_count++;
    return e == cudaSuccess;
}

// -------------------------------------------------------------------------------------------------
// Deterministic 256-bit content hash (zero sampling, zero pointer addresses)
// -------------------------------------------------------------------------------------------------
struct AitvlHash256 {
    uint64_t h[4] = { 0, 0, 0, 0 };
    bool operator==(const AitvlHash256 & o) const {
        return h[0] == o.h[0] && h[1] == o.h[1] && h[2] == o.h[2] && h[3] == o.h[3];
    }
};

static inline uint64_t aitvl_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint64_t aitvl_mulmix64(uint64_t a, uint64_t b) {
#if defined(__SIZEOF_INT128__)
    __uint128_t r = (__uint128_t) a * (__uint128_t) b;
    return (uint64_t) r ^ (uint64_t) (r >> 64);
#else
    const uint64_t a0 = (uint32_t) a, a1 = a >> 32;
    const uint64_t b0 = (uint32_t) b, b1 = b >> 32;
    const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (uint32_t) p01 + (uint32_t) p10;
    const uint64_t lo = (p00 & 0xFFFFFFFFULL) | (mid << 32);
    const uint64_t hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
    return lo ^ hi;
#endif
}

struct AitvlHasher256 {
    uint64_t s[4] = {
        0x243f6a8885a308d3ULL,
        0x13198a2e03707344ULL,
        0xa4093822299f31d0ULL,
        0x082efa98ec4e6c89ULL
    };
    uint64_t total = 0;

    void add_u64(uint64_t v) {
        s[0] = aitvl_mulmix64(s[0] ^ v, 0x9e3779b97f4a7c15ULL);
        s[1] = aitvl_mulmix64(s[1] ^ aitvl_mix64(v + 1u), 0xbf58476d1ce4e5b9ULL);
        s[2] = aitvl_mulmix64(s[2] ^ (v + 0x517cc1b727220a95ULL), 0x94d049bb133111ebULL);
        s[3] = aitvl_mulmix64(s[3] ^ ((v << 17) | (v >> 47)), 0xd6e8feb86659fd93ULL);
        total += 8u;
    }

    void add_bytes(const void * data, size_t nbytes) {
        add_u64((uint64_t) nbytes);
        if (!data || nbytes == 0) return;
        const uint8_t * p = reinterpret_cast<const uint8_t *>(data);
        size_t i = 0;
        while (i + 32u <= nbytes) {
            uint64_t w0, w1, w2, w3;
            std::memcpy(&w0, p + i +  0u, 8);
            std::memcpy(&w1, p + i +  8u, 8);
            std::memcpy(&w2, p + i + 16u, 8);
            std::memcpy(&w3, p + i + 24u, 8);
            s[0] = aitvl_mulmix64(s[0] ^ w0, 0xa0761d6478bd642fULL);
            s[1] = aitvl_mulmix64(s[1] ^ w1, 0xe7037ed1a0b428dbULL);
            s[2] = aitvl_mulmix64(s[2] ^ w2, 0x8ebc6af09c88c6e3ULL);
            s[3] = aitvl_mulmix64(s[3] ^ w3, 0x589965cc75374cc3ULL);
            i += 32u;
        }
        uint64_t tail[4] = { 0, 0, 0, 0 };
        if (i < nbytes) {
            std::memcpy(tail, p + i, nbytes - i);
            s[0] = aitvl_mulmix64(s[0] ^ tail[0], 0xa0761d6478bd642fULL);
            s[1] = aitvl_mulmix64(s[1] ^ tail[1], 0xe7037ed1a0b428dbULL);
            s[2] = aitvl_mulmix64(s[2] ^ tail[2], 0x8ebc6af09c88c6e3ULL);
            s[3] = aitvl_mulmix64(s[3] ^ tail[3], 0x589965cc75374cc3ULL);
        }
        total += (uint64_t) nbytes;
    }

    AitvlHash256 finish() const {
        AitvlHash256 out;
        const uint64_t t = aitvl_mix64(total);
        out.h[0] = aitvl_mix64(s[0] ^ s[1] ^ t);
        out.h[1] = aitvl_mix64(s[1] ^ s[2] ^ (t * 0x9e3779b97f4a7c15ULL));
        out.h[2] = aitvl_mix64(s[2] ^ s[3] ^ (t + 0xbf58476d1ce4e5b9ULL));
        out.h[3] = aitvl_mix64(s[3] ^ s[0] ^ (t ^ 0x94d049bb133111ebULL));
        return out;
    }
};

struct AitvlColPlanKey {
    int dev = 0;
    int64_t K = 0;
    int B_blk = 0;
    int n_blk_h = 0;
    int64_t rb = 0;
    uint8_t flags = 0; // bit0: has_plan, bit1: is_diag_only, bit2: allow_href, bit3: use_ldlq, bit4: want_ait2v_intra_ldlq
    AitvlHash256 digest;

    bool operator==(const AitvlColPlanKey & o) const {
        return dev == o.dev && K == o.K && B_blk == o.B_blk && n_blk_h == o.n_blk_h &&
               rb == o.rb && flags == o.flags && digest == o.digest;
    }
};

struct AitvlRowPlanKey {
    int dev = 0;
    int64_t M = 0;
    size_t uo_elems = 0;
    AitvlHash256 digest;

    bool operator==(const AitvlRowPlanKey & o) const {
        return dev == o.dev && M == o.M && uo_elems == o.uo_elems && digest == o.digest;
    }
};

struct AitvlColPlanKeyHash {
    size_t operator()(const AitvlColPlanKey & k) const noexcept {
        return (size_t) (k.digest.h[0] ^ aitvl_mix64(k.digest.h[1] ^ (uint64_t) k.dev ^ ((uint64_t) k.flags << 16)));
    }
};

struct AitvlRowPlanKeyHash {
    size_t operator()(const AitvlRowPlanKey & k) const noexcept {
        return (size_t) (k.digest.h[0] ^ aitvl_mix64(k.digest.h[1] ^ (uint64_t) k.dev ^ (uint64_t) k.M));
    }
};

struct CachedColPlan {
    int dev = 0;
    bool has_cw = false;
    bool has_h_ldlq = false;
    bool has_full_U = false;
    std::vector<float> col_w;
    std::vector<float> h_blocks;
    std::vector<float> u_blocks;
    std::vector<float> d_blocks;
    float * d_cw = nullptr;
    float * d_H_all = nullptr;
    float * d_U_blk = nullptr;
    float * d_D_blk = nullptr;
    float * d_U = nullptr;
    size_t dev_bytes = 0;

    ~CachedColPlan() {
        int prev_dev = -1;
        if (dev_bytes > 0) {
            if (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != dev) {
                (void) cudaSetDevice(dev);
            }
            aitvl_safe_cuda_free(d_cw);
            aitvl_safe_cuda_free(d_H_all);
            aitvl_safe_cuda_free(d_U_blk);
            aitvl_safe_cuda_free(d_D_blk);
            aitvl_safe_cuda_free(d_U);
            if (prev_dev >= 0 && prev_dev != dev) {
                (void) cudaSetDevice(prev_dev);
            }
        }
    }
};

struct CachedRowPlan {
    int dev = 0;
    float * d_Uo = nullptr;
    size_t dev_bytes = 0;

    ~CachedRowPlan() {
        int prev_dev = -1;
        if (dev_bytes > 0) {
            if (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != dev) {
                (void) cudaSetDevice(dev);
            }
            aitvl_safe_cuda_free(d_Uo);
            if (prev_dev >= 0 && prev_dev != dev) {
                (void) cudaSetDevice(prev_dev);
            }
        }
    }
};

// Combined thread-safe plan cache state (single lock eliminates lock-order hazards).
static std::mutex g_plan_mu;
static size_t g_plan_combined_bytes = 0;

template <typename Key, typename Entry, typename KeyHash>
struct AitvlLruPlanCache {
    struct Node {
        Key key;
        std::shared_ptr<Entry> entry;
        size_t bytes = 0;
    };
    struct InFlight {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        std::shared_ptr<Entry> entry;
        int rc = 0;
    };

    std::list<Node> lru;
    std::unordered_map<Key, typename std::list<Node>::iterator, KeyHash> map;
    std::unordered_map<Key, std::shared_ptr<InFlight>, KeyHash> inflight;

    void clear_locked() {
        for (auto & n : lru) {
            g_plan_combined_bytes = (g_plan_combined_bytes >= n.bytes) ? (g_plan_combined_bytes - n.bytes) : 0u;
        }
        lru.clear();
        map.clear();
    }

    size_t evict_unused_locked(size_t target_free_bytes) {
        size_t freed = 0;
        for (auto it = lru.end(); it != lru.begin() && freed < target_free_bytes; ) {
            --it;
            if (it->entry.use_count() == 1) {
                const size_t b = it->bytes;
                map.erase(it->key);
                it = lru.erase(it);
                g_plan_combined_bytes = (g_plan_combined_bytes >= b) ? (g_plan_combined_bytes - b) : 0u;
                freed += b;
            }
        }
        return freed;
    }

    size_t evict_to_budget_locked(size_t budget, size_t need) {
        size_t freed = 0;
        for (auto it = lru.end(); it != lru.begin() && (need > budget || g_plan_combined_bytes > budget - need); ) {
            --it;
            if (it->entry.use_count() == 1) {
                const size_t b = it->bytes;
                map.erase(it->key);
                it = lru.erase(it);
                g_plan_combined_bytes = (g_plan_combined_bytes >= b) ? (g_plan_combined_bytes - b) : 0u;
                freed += b;
            }
        }
        return freed;
    }
};

static AitvlLruPlanCache<AitvlColPlanKey, CachedColPlan, AitvlColPlanKeyHash> g_col_plan_cache;
static AitvlLruPlanCache<AitvlRowPlanKey, CachedRowPlan, AitvlRowPlanKeyHash> g_row_plan_cache;

// Evict unused cached plans from both col and row caches (LRU order, never evicting active refs).
static size_t aitvl_evict_unused_plans(size_t target_bytes) {
    std::lock_guard<std::mutex> lk(g_plan_mu);
    const size_t f1 = g_col_plan_cache.evict_unused_locked(target_bytes);
    const size_t rem = (target_bytes > f1) ? (target_bytes - f1) : 0u;
    const size_t f2 = (rem > 0) ? g_row_plan_cache.evict_unused_locked(rem) : 0u;
    return f1 + f2;
}

static void aitvl_evict_plans_for_budget_locked(size_t budget, size_t est_bytes) {
    g_col_plan_cache.evict_to_budget_locked(budget, est_bytes);
    if (est_bytes > budget || g_plan_combined_bytes > budget - est_bytes) {
        g_row_plan_cache.evict_to_budget_locked(budget, est_bytes);
    }
}

template <typename CacheT, typename Key, typename Entry, typename Builder>
static int aitvl_plan_get_or_build(
        CacheT & cache, int dev, const Key & key, size_t est_bytes,
        bool & is_hit, std::shared_ptr<Entry> & out, Builder && build_fn) {
    is_hit = false;
    out.reset();
    const size_t budget = aitvl_plan_cache_budget_bytes(dev);
    using InFlightT = typename CacheT::InFlight;
    std::shared_ptr<InFlightT> wait_job;
    std::shared_ptr<InFlightT> my_job;
    {
        std::lock_guard<std::mutex> lk(g_plan_mu);
        if (budget > 0) {
            auto mit = cache.map.find(key);
            if (mit != cache.map.end()) {
                cache.lru.splice(cache.lru.begin(), cache.lru, mit->second);
                out = mit->second->entry;
                is_hit = true;
                return 0;
            }
            // Evict unused entries across BOTH caches BEFORE allocating the new plan.
            aitvl_evict_plans_for_budget_locked(budget, est_bytes);
        }
        auto iit = cache.inflight.find(key);
        if (iit != cache.inflight.end()) {
            wait_job = iit->second;
        } else {
            my_job = std::make_shared<InFlightT>();
            cache.inflight.emplace(key, my_job);
        }
    }
    if (wait_job) {
        std::unique_lock<std::mutex> wlk(wait_job->mu);
        wait_job->cv.wait(wlk, [&]() { return wait_job->done; });
        if (wait_job->rc == 0 && wait_job->entry) {
            out = wait_job->entry;
            is_hit = true;
            return 0;
        }
        return wait_job->rc ? wait_job->rc : -10;
    }

    // Exception-safe RAII notifier so waiters can never hang if build_fn throws.
    struct InFlightGuard {
        CacheT & cache;
        const Key & key;
        std::shared_ptr<InFlightT> job;
        std::shared_ptr<Entry> built;
        int rc = -10;
        bool committed = false;
        ~InFlightGuard() {
            if (!committed) {
                {
                    std::lock_guard<std::mutex> lk(g_plan_mu);
                    cache.inflight.erase(key);
                }
                {
                    std::lock_guard<std::mutex> wlk(job->mu);
                    job->entry.reset();
                    job->rc = rc;
                    job->done = true;
                }
                job->cv.notify_all();
            }
        }
    } guard{cache, key, my_job, nullptr, -10, false};

    guard.rc = build_fn(guard.built);
    {
        std::lock_guard<std::mutex> lk(g_plan_mu);
        if (guard.rc == 0 && guard.built && budget > 0 && guard.built->dev_bytes <= budget) {
            auto mit = cache.map.find(key);
            if (mit != cache.map.end()) {
                cache.lru.splice(cache.lru.begin(), cache.lru, mit->second);
                guard.built = mit->second->entry;
            } else {
                aitvl_evict_plans_for_budget_locked(budget, guard.built->dev_bytes);
                if (g_plan_combined_bytes <= budget - guard.built->dev_bytes) {
                    cache.lru.push_front(typename CacheT::Node{key, guard.built, guard.built->dev_bytes});
                    cache.map.emplace(key, cache.lru.begin());
                    g_plan_combined_bytes += guard.built->dev_bytes;
                }
            }
        }
        cache.inflight.erase(key);
    }
    {
        std::lock_guard<std::mutex> wlk(my_job->mu);
        my_job->entry = guard.built;
        my_job->rc = guard.rc;
        my_job->done = true;
    }
    guard.committed = true;
    my_job->cv.notify_all();
    if (guard.rc == 0) out = guard.built;
    return guard.rc;
}

// Per-device allocation lock + active-lane tracking (prevents concurrent lanes from over-claiming free VRAM).
// Strict lock order: g_coop_launch_mu -> g_plan_mu OR g_vram_alloc_mu (NEVER hold g_vram_alloc_mu and g_plan_mu together!).
static std::mutex g_vram_alloc_mu;
static std::unordered_map<int, int> g_active_enc_calls;

struct AitvlActiveLaneGuard {
    int dev = 0;
    bool active = false;
    explicit AitvlActiveLaneGuard(int d, bool count_lane = true) : dev(d), active(count_lane) {
        if (!active) return;
        std::lock_guard<std::mutex> lk(g_vram_alloc_mu);
        g_active_enc_calls[dev]++;
    }
    ~AitvlActiveLaneGuard() {
        if (!active) return;
        std::lock_guard<std::mutex> lk(g_vram_alloc_mu);
        auto it = g_active_enc_calls.find(dev);
        if (it != g_active_enc_calls.end()) {
            it->second = std::max(0, it->second - 1);
        }
    }
};

// Allocate device memory with one evict-unused-plans-and-retry pass on OOM.
static cudaError_t aitvl_malloc_with_evict(void ** p, size_t bytes) {
    cudaError_t e;
    {
        std::lock_guard<std::mutex> lk(g_vram_alloc_mu);
        e = cudaMalloc(p, bytes);
        if (e == cudaSuccess) return cudaSuccess;
        (void) cudaGetLastError();
    }
    // Release g_vram_alloc_mu before acquiring g_plan_mu to preserve strict lock independence.
    if (aitvl_evict_unused_plans(bytes) > 0) {
        std::lock_guard<std::mutex> lk(g_vram_alloc_mu);
        e = cudaMalloc(p, bytes);
        if (e == cudaSuccess) return cudaSuccess;
        (void) cudaGetLastError();
    }
    return e;
}

// Process-wide mutex serializing cooperative launches across concurrent lanes (prevents deadlock).
static std::mutex g_coop_launch_mu;

// One-time per-device properties, occupancy queries, and max-dynamic-SMEM attribute cache.
struct AitvlDeviceProps {
    int sms = 1;
    int coop_ok = 0;
};

struct AitvlOccKey {
    int dev = 0;
    const void * fn = nullptr;
    int block_size = 0;
    size_t dyn_smem = 0;
    bool operator==(const AitvlOccKey & o) const {
        return dev == o.dev && fn == o.fn && block_size == o.block_size && dyn_smem == o.dyn_smem;
    }
};

struct AitvlOccKeyHash {
    size_t operator()(const AitvlOccKey & k) const noexcept {
        const uint64_t p = (uint64_t) (uintptr_t) k.fn;
        return (size_t) aitvl_mix64(p ^ ((uint64_t) k.dev << 32) ^ (uint64_t) k.block_size ^ (uint64_t) k.dyn_smem);
    }
};

struct AitvlFuncAttrKey {
    int dev = 0;
    const void * fn = nullptr;
    bool operator==(const AitvlFuncAttrKey & o) const { return dev == o.dev && fn == o.fn; }
};

struct AitvlFuncAttrKeyHash {
    size_t operator()(const AitvlFuncAttrKey & k) const noexcept {
        return (size_t) aitvl_mix64(((uint64_t) (uintptr_t) k.fn) ^ ((uint64_t) k.dev << 32));
    }
};

static std::mutex g_dev_query_mu;
static std::unordered_map<int, AitvlDeviceProps> g_dev_props_cache;
static std::unordered_map<AitvlOccKey, int, AitvlOccKeyHash> g_occ_cache;
static std::unordered_map<AitvlFuncAttrKey, int, AitvlFuncAttrKeyHash> g_func_smem_cache;

static AitvlDeviceProps aitvl_get_dev_props_cached(int dev) {
    {
        std::lock_guard<std::mutex> lk(g_dev_query_mu);
        auto it = g_dev_props_cache.find(dev);
        if (it != g_dev_props_cache.end()) return it->second;
    }
    AitvlDeviceProps p;
    int sms = 0, coop_ok = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
        p.sms = sms;
    } else {
        p.sms = aitvl_get_sm_count();
    }
    if (cudaDeviceGetAttribute(&coop_ok, cudaDevAttrCooperativeLaunch, dev) == cudaSuccess) {
        p.coop_ok = coop_ok;
    }
    std::lock_guard<std::mutex> lk(g_dev_query_mu);
    g_dev_props_cache[dev] = p;
    return p;
}

template <typename FnPtr>
static int aitvl_get_occ_cached(int dev, FnPtr fn, int block_size, size_t dyn_smem) {
    const AitvlOccKey key{dev, reinterpret_cast<const void *>(fn), block_size, dyn_smem};
    {
        std::lock_guard<std::mutex> lk(g_dev_query_mu);
        auto it = g_occ_cache.find(key);
        if (it != g_occ_cache.end()) return it->second;
    }
    int max_bps = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_bps, fn, block_size, dyn_smem) != cudaSuccess) {
        (void) cudaGetLastError();
        max_bps = 0;
    }
    std::lock_guard<std::mutex> lk(g_dev_query_mu);
    g_occ_cache[key] = max_bps;
    return max_bps;
}

template <typename FnPtr>
static void aitvl_ensure_func_max_smem_cached(int dev, FnPtr fn, int smem_bytes) {
    const AitvlFuncAttrKey key{dev, reinterpret_cast<const void *>(fn)};
    std::lock_guard<std::mutex> lk(g_dev_query_mu);
    auto it = g_func_smem_cache.find(key);
    if (it != g_func_smem_cache.end() && it->second >= smem_bytes) return;
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes) == cudaSuccess) {
        g_func_smem_cache[key] = smem_bytes;
    } else {
        (void) cudaGetLastError();
    }
}

static AitvlColPlanKey aitvl_make_col_plan_key(
        int dev, int64_t K, int B_blk, int n_blk_h,
        const ai4_v3_hess_plan * plan,
        bool allow_href, bool use_ldlq, bool want_ait2v_intra_ldlq) {
    AitvlColPlanKey k;
    k.dev = dev;
    k.K = K;
    k.B_blk = B_blk;
    k.n_blk_h = n_blk_h;
    k.rb = plan ? plan->rb : 0;
    k.flags = (plan ? 1u : 0u)
            | ((plan && plan->is_diag_only) ? 2u : 0u)
            | (allow_href ? 4u : 0u)
            | (use_ldlq ? 8u : 0u)
            | (want_ait2v_intra_ldlq ? 16u : 0u);
    AitvlHasher256 hasher;
    hasher.add_u64((uint64_t) k.K);
    hasher.add_u64((uint64_t) k.B_blk);
    hasher.add_u64((uint64_t) k.n_blk_h);
    hasher.add_u64((uint64_t) k.rb);
    hasher.add_u64((uint64_t) k.flags);
    if (plan) {
        hasher.add_bytes(plan->S_ch.data(), plan->S_ch.size() * sizeof(float));
        const bool has_full_U = (!plan->is_diag_only && (int64_t) plan->U_rot.size() == K * K);
        if (has_full_U) {
            hasher.add_bytes(plan->U_rot.data(), plan->U_rot.size() * sizeof(float));
        } else {
            hasher.add_u64(0u);
        }
        const bool has_g01 = (plan->is_diag_only && plan->rb == 256 &&
                              K >= 256 && (int64_t) plan->G01_diag.size() >= (K / 256) * 128 * 128);
        if (has_g01) {
            hasher.add_bytes(plan->G01_diag.data(), plan->G01_diag.size() * sizeof(float));
        } else {
            hasher.add_u64(0u);
        }
    }
    k.digest = hasher.finish();
    return k;
}

static AitvlRowPlanKey aitvl_make_row_plan_key(int dev, int64_t M, const ai4_v3_row_hess_plan * row_plan) {
    AitvlRowPlanKey k;
    k.dev = dev;
    k.M = M;
    k.uo_elems = row_plan ? row_plan->U_O.size() : 0u;
    AitvlHasher256 hasher;
    hasher.add_u64((uint64_t) M);
    hasher.add_u64((uint64_t) k.uo_elems);
    if (row_plan && !row_plan->U_O.empty()) {
        hasher.add_bytes(row_plan->U_O.data(), row_plan->U_O.size() * sizeof(float));
    }
    k.digest = hasher.finish();
    return k;
}

static int aitvl_build_cached_col_plan(
        int dev, cudaStream_t stream, bool legacy_sync,
        ggml_type type, int64_t K, int B_blk, int n_blk_h,
        const ai4_v3_hess_plan * plan,
        bool allow_href, bool use_ldlq, bool want_ait2v_intra_ldlq,
        std::shared_ptr<CachedColPlan> & out) {
    auto entry = std::make_shared<CachedColPlan>();
    entry->dev = dev;
    entry->has_cw = aitvl_extract_col_weights(plan, K, entry->col_w);
    entry->has_h_ldlq = allow_href && use_ldlq && plan != nullptr && aitvl_build_h_blocks(plan, K, B_blk, entry->h_blocks);
    entry->has_full_U = entry->has_h_ldlq && !plan->is_diag_only && (int64_t) plan->U_rot.size() == K * K && n_blk_h > 1;
    if (entry->has_h_ldlq && want_ait2v_intra_ldlq && type == GGML_TYPE_AIT2V) {
        aitvl_build_blk_ldlq(entry->h_blocks, n_blk_h, B_blk, entry->u_blocks, entry->d_blocks);
    }

    bool need_sync = false;
    auto fail_cleanup = [&](int err_code) -> int {
        if (need_sync) (void) aitvl_sync_stream(stream, legacy_sync, nullptr);
        return err_code;
    };
    auto check_alloc = [&](cudaError_t e) -> int {
        if (e == cudaSuccess) return 0;
        return (e == cudaErrorMemoryAllocation) ? -10 : -11;
    };
    auto check_xfer = [&](cudaError_t e) -> int {
        if (e == cudaSuccess) return 0;
        return (e == cudaErrorMemoryAllocation) ? -10 : -11;
    };
    if (entry->has_cw) {
        const size_t bytes = (size_t) K * sizeof(float);
        int ec = check_alloc(aitvl_malloc_with_evict(reinterpret_cast<void **>(&entry->d_cw), bytes));
        if (ec != 0) return fail_cleanup(ec);
        entry->dev_bytes += bytes;
        ec = check_xfer(cudaMemcpyAsync(entry->d_cw, entry->col_w.data(), bytes, cudaMemcpyHostToDevice, stream));
        if (ec != 0) return fail_cleanup(ec);
        need_sync = true;
    }
    if (entry->has_h_ldlq && !entry->h_blocks.empty()) {
        const size_t bytes = entry->h_blocks.size() * sizeof(float);
        int ec = check_alloc(aitvl_malloc_with_evict(reinterpret_cast<void **>(&entry->d_H_all), bytes));
        if (ec != 0) return fail_cleanup(ec);
        entry->dev_bytes += bytes;
        ec = check_xfer(cudaMemcpyAsync(entry->d_H_all, entry->h_blocks.data(), bytes, cudaMemcpyHostToDevice, stream));
        if (ec != 0) return fail_cleanup(ec);
        need_sync = true;
    }
    if (entry->has_h_ldlq && type == GGML_TYPE_AIT2V && !entry->u_blocks.empty()) {
        const size_t ub = entry->u_blocks.size() * sizeof(float);
        const size_t db = entry->d_blocks.size() * sizeof(float);
        int ec = check_alloc(aitvl_malloc_with_evict(reinterpret_cast<void **>(&entry->d_U_blk), ub));
        if (ec != 0) return fail_cleanup(ec);
        entry->dev_bytes += ub;
        ec = check_xfer(cudaMemcpyAsync(entry->d_U_blk, entry->u_blocks.data(), ub, cudaMemcpyHostToDevice, stream));
        if (ec != 0) return fail_cleanup(ec);
        ec = check_alloc(aitvl_malloc_with_evict(reinterpret_cast<void **>(&entry->d_D_blk), db));
        if (ec != 0) return fail_cleanup(ec);
        entry->dev_bytes += db;
        ec = check_xfer(cudaMemcpyAsync(entry->d_D_blk, entry->d_blocks.data(), db, cudaMemcpyHostToDevice, stream));
        if (ec != 0) return fail_cleanup(ec);
        need_sync = true;
    }
    if (entry->has_full_U) {
        const size_t bytes = (size_t) K * (size_t) K * sizeof(float);
        int ec = check_alloc(aitvl_malloc_with_evict(reinterpret_cast<void **>(&entry->d_U), bytes));
        if (ec != 0) return fail_cleanup(ec);
        entry->dev_bytes += bytes;
        ec = check_xfer(cudaMemcpyAsync(entry->d_U, plan->U_rot.data(), bytes, cudaMemcpyHostToDevice, stream));
        if (ec != 0) return fail_cleanup(ec);
        need_sync = true;
    }
    // Wait until H2D uploads complete before exposing read-only pointers to other streams.
    if (need_sync && !aitvl_sync_stream(stream, legacy_sync, nullptr)) return -11;
    out = std::move(entry);
    return 0;
}

static int aitvl_build_cached_row_plan(
        int dev, cudaStream_t stream, bool legacy_sync,
        int64_t M, const ai4_v3_row_hess_plan * row_plan,
        std::shared_ptr<CachedRowPlan> & out) {
    auto entry = std::make_shared<CachedRowPlan>();
    entry->dev = dev;
    const size_t uo_bytes = (size_t) M * (size_t) M * sizeof(float);
    const cudaError_t ae = aitvl_malloc_with_evict(reinterpret_cast<void **>(&entry->d_Uo), uo_bytes);
    if (ae != cudaSuccess) return (ae == cudaErrorMemoryAllocation) ? -10 : -11;
    entry->dev_bytes = uo_bytes;
    if (cudaMemcpyAsync(entry->d_Uo, row_plan->U_O.data(), uo_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        (void) aitvl_sync_stream(stream, legacy_sync, nullptr);
        return -11;
    }
    if (!aitvl_sync_stream(stream, legacy_sync, nullptr)) return -11;
    out = std::move(entry);
    return 0;
}

struct AitvlEncCache {
    int dev = 0;
    cudaStream_t stream = 0;
    bool owns_stream = false;
    bool legacy_mode = false;

    // Grow-only persistent device arena slots (never freed until trim/destroy or strict growth).
    AitvlArenaSlot s_x, s_sc, s_w;
    AitvlArenaSlot s_Yfull, s_blk_buf, s_sc_fb, s_num, s_den, s_yblk, s_E;
    AitvlArenaSlot s_scratch; // shared mutually-exclusive scratch for bp/bp_p/bp_b/bp_q/tail_b/vbuf/dp/cost
    AitvlArenaSlot s_coop;
    AitvlArenaSlot s_W_in_tmp, s_pis_tmp;
    AitvlArenaSlot s_ts_W_s, s_ts_X, s_ts_Q, s_ts_E, s_ts_dst, s_ts_pis;
    // Grow-only batching slots (freed in free_all_slots() / aitvl_cuda_release_caches()).
    AitvlArenaSlot s_b_W, s_b_X, s_b_Q, s_b_E, s_b_dst;
    AitvlArenaSlot s_b_blk_X, s_b_blk_dst, s_b_pis;
    AitvlArenaSlot s_b_cw, s_b_H, s_b_Ublk, s_b_Dblk, s_b_U, s_b_Uo;

    // Current-call carved pointers inside s_scratch
    uint16_t * d_bp_p   = nullptr;
    uint8_t  * d_bp_b   = nullptr;
    uint32_t * d_bp_q   = nullptr;
    uint8_t  * d_tail_b = nullptr;
    float    * d_vbuf   = nullptr;
    uint8_t  * d_bp     = nullptr;
    float    * d_dp     = nullptr;
    half     * d_cost   = nullptr;

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    cublasHandle_t cublas = nullptr;
    AitvlEncCtxStats stats{};

    void free_slot(AitvlArenaSlot & s) {
        if (s.ptr) {
            aitvl_safe_cuda_free(s.ptr);
            stats.arena_free_count++;
            if (stats.arena_bytes >= s.cap) stats.arena_bytes -= s.cap;
            else stats.arena_bytes = 0u;
            s.ptr = nullptr;
            s.cap = 0u;
        }
    }

    void free_all_slots() {
        free_slot(s_x); free_slot(s_sc); free_slot(s_w);
        free_slot(s_Yfull); free_slot(s_blk_buf); free_slot(s_sc_fb);
        free_slot(s_num); free_slot(s_den); free_slot(s_yblk); free_slot(s_E);
        free_slot(s_scratch); free_slot(s_coop);
        free_slot(s_W_in_tmp); free_slot(s_pis_tmp);
        free_slot(s_ts_W_s); free_slot(s_ts_X); free_slot(s_ts_Q);
        free_slot(s_ts_E); free_slot(s_ts_dst); free_slot(s_ts_pis);
        free_slot(s_b_W); free_slot(s_b_X); free_slot(s_b_Q); free_slot(s_b_E); free_slot(s_b_dst);
        free_slot(s_b_blk_X); free_slot(s_b_blk_dst); free_slot(s_b_pis);
        free_slot(s_b_cw); free_slot(s_b_H); free_slot(s_b_Ublk); free_slot(s_b_Dblk); free_slot(s_b_U); free_slot(s_b_Uo);
        d_bp_p = nullptr; d_bp_b = nullptr; d_bp_q = nullptr;
        d_tail_b = nullptr; d_vbuf = nullptr; d_bp = nullptr;
        d_dp = nullptr; d_cost = nullptr;
    }

    void destroy_handles() {
        if (cublas) {
            (void) cublasDestroy(cublas);
            cublas = nullptr;
        }
        if (ev0) {
            cudaError_t e = cudaEventDestroy(ev0);
            if (e != cudaSuccess && e != cudaErrorCudartUnloading) (void) cudaGetLastError();
            ev0 = nullptr;
        }
        if (ev1) {
            cudaError_t e = cudaEventDestroy(ev1);
            if (e != cudaSuccess && e != cudaErrorCudartUnloading) (void) cudaGetLastError();
            ev1 = nullptr;
        }
        if (owns_stream && stream) {
            cudaError_t e = cudaStreamDestroy(stream);
            if (e != cudaSuccess && e != cudaErrorCudartUnloading) (void) cudaGetLastError();
            stream = 0;
            owns_stream = false;
        }
    }

    ~AitvlEncCache() {
        int prev_dev = -1;
        const bool need_dev_restore = (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != dev);
        if (need_dev_restore) (void) cudaSetDevice(dev);
        if (!legacy_mode && owns_stream && stream) {
            cudaError_t e = cudaStreamSynchronize(stream);
            if (e != cudaSuccess && e != cudaErrorCudartUnloading) (void) cudaGetLastError();
        }
        free_all_slots();
        destroy_handles();
        if (need_dev_restore && prev_dev >= 0) (void) cudaSetDevice(prev_dev);
    }

    void free_transient_slots() {
        free_slot(s_scratch);
        free_slot(s_coop);
        d_bp_p = nullptr; d_bp_b = nullptr; d_bp_q = nullptr;
        d_tail_b = nullptr; d_vbuf = nullptr; d_bp = nullptr;
        d_dp = nullptr; d_cost = nullptr;
    }

    void free_ts_gpu_only_slots() {
        free_slot(s_ts_W_s);
        free_slot(s_ts_Q);
        free_slot(s_ts_dst);
        free_slot(s_ts_pis);
    }

    bool ensure_slot(AitvlArenaSlot & s, size_t need_bytes, bool sync_before_free = true, bool allow_trim_transient = false) {
        if (need_bytes == 0u) return true;
        if (need_bytes <= s.cap && s.ptr != nullptr) return true;
        if (s.ptr != nullptr) {
            if (sync_before_free) {
                (void) aitvl_sync_stream(stream, legacy_mode, &stats);
            }
            std::lock_guard<std::mutex> lk(g_vram_alloc_mu);
            free_slot(s);
        }
        void * p = nullptr;
        if (aitvl_malloc_with_evict(&p, need_bytes) != cudaSuccess) {
            if (allow_trim_transient && (&s != &s_scratch) && (&s != &s_coop) && (s_scratch.ptr || s_coop.ptr)) {
                (void) aitvl_sync_stream(stream, legacy_mode, &stats);
                {
                    std::lock_guard<std::mutex> lk(g_vram_alloc_mu);
                    free_transient_slots();
                }
                if (aitvl_malloc_with_evict(&p, need_bytes) != cudaSuccess) {
                    return false;
                }
            } else {
                return false;
            }
        }
        s.ptr = p;
        s.cap = need_bytes;
        stats.arena_alloc_count++;
        stats.arena_bytes += need_bytes;
        if (stats.arena_bytes > stats.arena_hwm_bytes) stats.arena_hwm_bytes = stats.arena_bytes;
        return true;
    }

    bool ensure_cublas() {
        if (!cublas) {
            if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) { cublas = nullptr; return false; }
            cublasSetMathMode(cublas, CUBLAS_DEFAULT_MATH);
        }
        if (cublasSetStream(cublas, stream) != CUBLAS_STATUS_SUCCESS) return false;
        return true;
    }

    bool ensure_coop(size_t bytes) {
        return ensure_slot(s_coop, bytes, /*sync_before_free=*/true);
    }

    bool ensure_scratch_2(size_t b0, void ** p0, size_t b1, void ** p1) {
        const size_t o0 = 0u;
        const size_t o1 = aitvl_align256(o0 + b0);
        const size_t tot = aitvl_align256(o1 + b1);
        if (!ensure_slot(s_scratch, tot, /*sync_before_free=*/true)) return false;
        uint8_t * base = reinterpret_cast<uint8_t *>(s_scratch.ptr);
        if (p0) *p0 = b0 ? (base + o0) : nullptr;
        if (p1) *p1 = b1 ? (base + o1) : nullptr;
        return true;
    }

    bool ensure_scratch_4(size_t b0, void ** p0, size_t b1, void ** p1, size_t b2, void ** p2, size_t b3, void ** p3) {
        const size_t o0 = 0u;
        const size_t o1 = aitvl_align256(o0 + b0);
        const size_t o2 = aitvl_align256(o1 + b1);
        const size_t o3 = aitvl_align256(o2 + b2);
        const size_t tot = aitvl_align256(o3 + b3);
        if (!ensure_slot(s_scratch, tot, /*sync_before_free=*/true)) return false;
        uint8_t * base = reinterpret_cast<uint8_t *>(s_scratch.ptr);
        if (p0) *p0 = b0 ? (base + o0) : nullptr;
        if (p1) *p1 = b1 ? (base + o1) : nullptr;
        if (p2) *p2 = b2 ? (base + o2) : nullptr;
        if (p3) *p3 = b3 ? (base + o3) : nullptr;
        return true;
    }

    bool ensure_scratch_1(size_t b0, void ** p0) {
        return ensure_scratch_2(b0, p0, 0u, nullptr);
    }

    bool ensure_scratch_3(size_t b0, void ** p0, size_t b1, void ** p1, size_t b2, void ** p2) {
        return ensure_scratch_4(b0, p0, b1, p1, b2, p2, 0u, nullptr);
    }

    size_t vram_budget_with_reusable(size_t cap_bytes, size_t reusable_bytes) const {
        int active_lanes = 1;
        size_t free_b = 0, total_b = 0;
        {
            std::lock_guard<std::mutex> lk(g_vram_alloc_mu);
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || total_b == 0) {
                return std::min<size_t>(cap_bytes, 256ULL << 20);
            }
            auto it = g_active_enc_calls.find(dev);
            if (it != g_active_enc_calls.end() && it->second > 1) {
                active_lanes = it->second;
            }
        }
        if (const char * ml = std::getenv("AMP_ENC_MAX_LANES")) {
            const int v = std::atoi(ml);
            if (v > active_lanes) active_lanes = v;
        }
        const size_t reserve = std::max<size_t>(512ULL << 20, total_b / 8u);
        const size_t eff_free = free_b + reusable_bytes;
        if (eff_free <= reserve) return 0u;
        const size_t usable_all = ((eff_free - reserve) / 4u) * 3u;
        // When multiple lanes are active simultaneously, share the unclaimed free headroom fairly
        // so the first lane cannot claim 75% of the card and starve sibling lanes.
        size_t share = usable_all;
        if (active_lanes > 1) {
            const size_t net_free = (free_b > reserve) ? (((free_b - reserve) / 4u) * 3u) : 0u;
            share = reusable_bytes + (net_free / (size_t) active_lanes);
            share = std::min(share, usable_all);
        }
        return std::min(cap_bytes, std::max(share, std::min(cap_bytes, reusable_bytes)));
    }
};

struct AitvlEncCtx {
    AitvlEncCache cache;
};

static thread_local struct TlsAitvlEncCtx {
    AitvlEncCtx * ctx = nullptr;
    ~TlsAitvlEncCtx() {
        if (ctx) {
            aitvl_enc_ctx_destroy(ctx);
            ctx = nullptr;
        }
    }
} g_tls_aitvl_ctx;

AitvlEncCtx * aitvl_enc_ctx_create(void) {
    auto * ctx = new AitvlEncCtx();
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        delete ctx;
        return nullptr;
    }
    ctx->cache.dev = dev;
    ctx->cache.legacy_mode = false;
    if (cudaStreamCreateWithFlags(&ctx->cache.stream, cudaStreamNonBlocking) != cudaSuccess) {
        delete ctx;
        return nullptr;
    }
    ctx->cache.owns_stream = true;
    return ctx;
}

void aitvl_enc_ctx_destroy(AitvlEncCtx * ctx) {
    delete ctx;
}

void aitvl_enc_ctx_trim(AitvlEncCtx * ctx) {
    AitvlEncCtx * target = ctx ? ctx : g_tls_aitvl_ctx.ctx;
    if (!target) return;
    if (target->cache.owns_stream && target->cache.stream) {
        (void) aitvl_sync_stream(target->cache.stream, target->cache.legacy_mode, &target->cache.stats);
    }
    target->cache.free_all_slots();
}

void aitvl_enc_ctx_get_stats(const AitvlEncCtx * ctx, AitvlEncCtxStats * out) {
    if (!out) return;
    if (!ctx) { *out = AitvlEncCtxStats{}; return; }
    *out = ctx->cache.stats;
}

void aitvl_enc_ctx_reset_stats(AitvlEncCtx * ctx) {
    if (!ctx) return;
    const size_t cur_b = ctx->cache.stats.arena_bytes;
    const size_t hwm_b = ctx->cache.stats.arena_hwm_bytes;
    ctx->cache.stats = AitvlEncCtxStats{};
    ctx->cache.stats.arena_bytes = cur_b;
    ctx->cache.stats.arena_hwm_bytes = hwm_b;
}

void aitvl_enc_plan_cache_clear(void) {
    std::lock_guard<std::mutex> lk(g_plan_mu);
    g_col_plan_cache.clear_locked();
    g_row_plan_cache.clear_locked();
}

void aitvl_cuda_release_caches(void) {
    if (g_tls_aitvl_ctx.ctx) {
        aitvl_enc_ctx_destroy(g_tls_aitvl_ctx.ctx);
        g_tls_aitvl_ctx.ctx = nullptr;
    }
    aitvl_enc_plan_cache_clear();
}

static AitvlEncCtx * aitvl_get_tls_ctx(void) {
    if (!g_tls_aitvl_ctx.ctx) {
        g_tls_aitvl_ctx.ctx = aitvl_enc_ctx_create();
    } else {
        int cur_dev = 0;
        if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev != g_tls_aitvl_ctx.ctx->cache.dev) {
            aitvl_enc_ctx_destroy(g_tls_aitvl_ctx.ctx);
            g_tls_aitvl_ctx.ctx = aitvl_enc_ctx_create();
        }
    }
    return g_tls_aitvl_ctx.ctx;
}

int aitvl_cuda_test_rot_and_init_scales(
        AitvlEncCtx * ctx,
        const float * W_host, int64_t M, int64_t K,
        const float * pis_host, const float * col_w_host,
        bool is_ait25v, float def_unit,
        float * x_rot_gpu_out, float * d_init_gpu_out) {
    if (!W_host || !x_rot_gpu_out || !d_init_gpu_out || M <= 0 || K <= 0 || (K % 256) != 0) return 1;
    AitvlEncCtx local_ctx;
    AitvlEncCtx * use = ctx ? ctx : aitvl_get_tls_ctx();
    if (!use) use = &local_ctx;
    AitvlEncCache & c = use->cache;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || (!c.legacy_mode && dev != c.dev)) return -30;
    const cudaStream_t stream = c.stream;
    const int n_seg = is_ait25v ? ggml_ait25v_n_seg(K) : 1;
    const size_t x_bytes = (size_t) M * (size_t) K * sizeof(float);
    const size_t sc_bytes = (size_t) M * (size_t) n_seg * sizeof(float);
    const size_t k_bytes = (size_t) K * sizeof(float);
    if (!c.ensure_slot(c.s_W_in_tmp, x_bytes) ||
        !c.ensure_slot(c.s_x, x_bytes) ||
        !c.ensure_slot(c.s_sc, sc_bytes) ||
        (pis_host && !c.ensure_slot(c.s_pis_tmp, k_bytes)) ||
        (col_w_host && !c.ensure_slot(c.s_ts_pis, k_bytes))) {
        return -10;
    }
    float * d_W = reinterpret_cast<float *>(c.s_W_in_tmp.ptr);
    float * d_x = reinterpret_cast<float *>(c.s_x.ptr);
    float * d_sc = reinterpret_cast<float *>(c.s_sc.ptr);
    float * d_pis = pis_host ? reinterpret_cast<float *>(c.s_pis_tmp.ptr) : nullptr;
    float * d_cw = col_w_host ? reinterpret_cast<float *>(c.s_ts_pis.ptr) : nullptr;

    if (cudaMemcpyAsync(d_W, W_host, x_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) return -11;
    if (d_pis && cudaMemcpyAsync(d_pis, pis_host, k_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) return -11;
    if (d_cw && cudaMemcpyAsync(d_cw, col_w_host, k_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) return -11;

    const dim3 rot_g((unsigned) (K / 256), (unsigned) std::min<int64_t>(M, 65535));
    k_aitvl_rot256<<<rot_g, 256, 0, stream>>>(d_W, d_x, (int) M, (int) K, d_pis);
    if (cudaGetLastError() != cudaSuccess) return -11;
    const dim3 sc_g((unsigned) n_seg, (unsigned) std::min<int64_t>(M, 65535));
    k_aitvl_init_scales<<<sc_g, 256, 0, stream>>>(d_x, d_cw, d_sc, (int) M, (int) K, n_seg, is_ait25v, def_unit);
    if (cudaGetLastError() != cudaSuccess) return -11;
    if (cudaMemcpyAsync(x_rot_gpu_out, d_x, x_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaMemcpyAsync(d_init_gpu_out, d_sc, sc_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        (void) aitvl_sync_stream(stream, c.legacy_mode, &c.stats);
        return -11;
    }
    if (!aitvl_sync_stream(stream, c.legacy_mode, &c.stats)) return -11;
    return 0;
}

struct AitvlBatchView {
    int            B_cur        = 1;
    int            exp_rows     = 0;
    size_t         cw_stride    = 0;
    size_t         h_stride     = 0;
    size_t         ub_stride    = 0;
    size_t         db_stride    = 0;
    size_t         u_stride     = 0;
    bool           has_cw       = false;
    bool           has_h_ldlq   = false;
    bool           has_full_U   = false;
    const float *  d_cw         = nullptr;
    const float *  d_H_all      = nullptr;
    const float *  d_U_blk      = nullptr;
    const float *  d_D_blk      = nullptr;
    const float *  d_U          = nullptr;
    AitvlBatchStats * stats     = nullptr;
};

static int aitvl_cuda_encode_tensor_ex_impl(
        ggml_type type,
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms,
        AitvlEncCache & c,
        std::shared_ptr<const CachedColPlan> col_plan_override = nullptr,
        const float * d_W_in = nullptr,
        uint8_t * d_dst_out = nullptr,
        const AitvlBatchView * bv = nullptr) {
    const size_t sb = ggml_aitvl_slab_nbytes(type, K);
    if ((!W_host && !d_W_in) || (!dst_host && !d_dst_out) || sb == 0 || M <= 0 || (M % AITVL_SLAB_ROWS) != 0) return 1;
    if (opts.sink_cap > 0.0f && !ai4_v3_format_supports_sink(type)) {
        fprintf(stderr, "[aitvl-cuda] ERROR: dead-column error sink requested (sink_cap=%g) on unsupported format %s\n",
                (double) opts.sink_cap, ggml_type_name(type));
        return -2;
    }
    if (d_W_in && pis_host) return 3;
    if (dst_nbytes != (size_t) (M / AITVL_SLAB_ROWS) * sb) return 2;

    const int fmt_id = (type == GGML_TYPE_AIT175V) ? 0
                     : (type == GGML_TYPE_AIT2V)   ? 1
                     : (type == GGML_TYPE_AIT25V)  ? 2
                     : (type == GGML_TYPE_AIT3V)   ? 3
                     : (type == GGML_TYPE_AIT35V)  ? 4
                     : (type == GGML_TYPE_AIT3V2)  ? 5
                     : (type == GGML_TYPE_AIT35V2) ? 6
                     : (type == GGML_TYPE_AIT25V2) ? 7 : -1;
    if (fmt_id < 0) return -1;

    int cur_dev = 0;
    {
        const cudaError_t de = cudaGetDevice(&cur_dev);
        if (de != cudaSuccess) return (de == cudaErrorMemoryAllocation) ? -10 : -11;
    }
    if (!c.legacy_mode && cur_dev != c.dev) return -30;
    const cudaStream_t stream = c.stream;
    const bool legacy_sync = c.legacy_mode;
    const bool use_gpu_rot = (!d_W_in && aitvl_gpu_rot_enabled());
    const int early_exit = aitvl_refine_exit_enabled() ? 1 : 0;

    const int n_seg = (type == GGML_TYPE_AIT25V) ? ggml_ait25v_n_seg(K) : 1;
    const int B_blk = (type == GGML_TYPE_AIT175V || type == GGML_TYPE_AIT2V) ? 256 : ggml_aitvl_ring_k(K);
    const int n_blk_h = (int) (K / B_blk);
    const bool allow_href = (std::getenv("AMP_AITVL_NO_HREFINE") == nullptr || std::atoi(std::getenv("AMP_AITVL_NO_HREFINE")) == 0);
    const bool want_ait2v_intra_ldlq = (type == GGML_TYPE_AIT2V && aitvl_shifted_beam_enabled() && aitvl_intra_ldlq_enabled());

    int rc = 0;
    bool need_final_sync = false;
    const bool want_timing = (elapsed_ms != nullptr);
    auto cu_ok = [&](cudaError_t e) {
        if (e != cudaSuccess) {
            rc = (e == cudaErrorMemoryAllocation) ? -10 : -11;
            return false;
        }
        return true;
    };

    AitvlActiveLaneGuard lane_guard(cur_dev, col_plan_override == nullptr && bv == nullptr);
    const size_t est_col_plan_b = (plan ? (size_t) K * sizeof(float) : 0u)
        + ((allow_href && opts.use_ldlq && plan) ? (size_t) n_blk_h * (size_t) B_blk * (size_t) B_blk * sizeof(float) : 0u)
        + ((allow_href && opts.use_ldlq && plan && !plan->is_diag_only && (int64_t) plan->U_rot.size() == K * K && n_blk_h > 1)
           ? (size_t) K * (size_t) K * sizeof(float) : 0u);

    std::shared_ptr<const CachedColPlan> col_entry = col_plan_override;
    if (!col_entry && !bv) {
        if (!c.legacy_mode) {
            const AitvlColPlanKey ckey = aitvl_make_col_plan_key(cur_dev, K, B_blk, n_blk_h, plan, allow_href, opts.use_ldlq, want_ait2v_intra_ldlq);
            bool hit = false;
            std::shared_ptr<CachedColPlan> tmp;
            rc = aitvl_plan_get_or_build(g_col_plan_cache, cur_dev, ckey, est_col_plan_b, hit, tmp, [&](std::shared_ptr<CachedColPlan> & built) {
                return aitvl_build_cached_col_plan(cur_dev, stream, legacy_sync, type, K, B_blk, n_blk_h, plan, allow_href, opts.use_ldlq, want_ait2v_intra_ldlq, built);
            });
            if (rc != 0) return rc;
            if (hit) c.stats.plan_cache_hits++;
            else     c.stats.plan_cache_misses++;
            col_entry = std::move(tmp);
        } else {
            std::shared_ptr<CachedColPlan> tmp;
            rc = aitvl_build_cached_col_plan(cur_dev, stream, legacy_sync, type, K, B_blk, n_blk_h, plan, allow_href, opts.use_ldlq, want_ait2v_intra_ldlq, tmp);
            if (rc != 0) return rc;
            col_entry = std::move(tmp);
        }
    }

    const int    b_exp_rows  = bv ? bv->exp_rows  : 0;
    const int    b_cw_stride = bv ? (int) bv->cw_stride : 0;
    const int    b_h_stride  = bv ? (int) bv->h_stride  : 0;
    const size_t b_ub_stride = bv ? bv->ub_stride : 0u;
    const size_t b_db_stride = bv ? bv->db_stride : 0u;
    const size_t b_u_stride  = bv ? bv->u_stride  : 0u;

    const float * cw_h = (bv == nullptr && col_entry && col_entry->has_cw) ? col_entry->col_w.data() : nullptr;
    const bool has_h_ldlq = (bv ? bv->has_h_ldlq : (col_entry && col_entry->has_h_ldlq)) && allow_href && opts.use_ldlq;
    const bool has_full_U = has_h_ldlq && (bv ? bv->has_full_U : (col_entry && col_entry->has_full_U));
    const bool is_ring_fmt = (type == GGML_TYPE_AIT25V || type == GGML_TYPE_AIT3V || type == GGML_TYPE_AIT35V ||
                              type == GGML_TYPE_AIT3V2 || type == GGML_TYPE_AIT35V2 || type == GGML_TYPE_AIT25V2);
    const float def_unit = (type == GGML_TYPE_AIT2V)   ? AIT2V_DEFAULT_UNIT
                         : (type == GGML_TYPE_AIT25V)  ? AIT25V_DEFAULT_UNIT
                         : (type == GGML_TYPE_AIT3V)   ? AIT3V_DEFAULT_UNIT
                         : (type == GGML_TYPE_AIT35V)  ? AIT35V_DEFAULT_UNIT
                         : (type == GGML_TYPE_AIT3V2)  ? AIT3V2_DEFAULT_UNIT
                         : (type == GGML_TYPE_AIT35V2) ? AIT35V2_DEFAULT_UNIT
                         : (type == GGML_TYPE_AIT25V2) ? AIT25V2_DEFAULT_UNIT
                         :                               AIT175V_DEFAULT_UNIT;
    const size_t n_x_elems = (size_t) M * (size_t) K;
    const size_t n_sc_elems = (size_t) M * (size_t) n_seg;
    std::vector<float> x_rot;
    std::vector<float> d_init;
    if (!d_W_in && !use_gpu_rot) {
        // Rotate input matrix on host.
        x_rot.resize(n_x_elems);
        for (int64_t r = 0; r < M; ++r) {
            const float * wr = W_host + (size_t) r * (size_t) K;
            float * xr = x_rot.data() + (size_t) r * (size_t) K;
            float tmp[256];
            for (int64_t b = 0; b < K / 256; ++b) {
                for (int i = 0; i < 256; ++i) {
                    const int64_t col = b * 256 + i;
                    tmp[i] = pis_host ? wr[col] * ((pis_host[col] != 0.0f) ? (1.0f / pis_host[col]) : 1.0f) : wr[col];
                }
                aitvl_enc_rot256_h(tmp, xr + b * 256);
            }
        }

        // Build initial scales (per-row for AIT2V/AIT3V/AIT35V, per-2048-segment for AIT25V).
        d_init.assign(n_sc_elems, 0.0f);
        for (int64_t r = 0; r < M; ++r) {
            if (type == GGML_TYPE_AIT25V) {
                for (int seg = 0; seg < n_seg; ++seg) {
                    const int64_t k0 = (int64_t) seg * AIT25V_K_SEG;
                    const int64_t k1 = std::min<int64_t>(k0 + AIT25V_K_SEG, K);
                    const float rms = host_w_rms(x_rot.data() + (size_t) r * K + k0, cw_h ? (cw_h + k0) : nullptr, k1 - k0);
                    d_init[(size_t) r * n_seg + seg] = (rms > 1e-12f) ? (rms * def_unit) : 0.0f;
                }
            } else {
                const float rms = host_w_rms(x_rot.data() + (size_t) r * K, cw_h, K);
                d_init[(size_t) r] = (rms > 1e-12f) ? (rms * def_unit) : 0.0f;
            }
        }
    }

    const size_t h_blk_floats = (size_t) B_blk * (size_t) B_blk;
    const int64_t mb = M * (int64_t) B_blk;
    const bool sync_per_chunk = legacy_sync && (d_dst_out == nullptr);

    float * d_x = nullptr, * d_sc = nullptr;
    const float * d_cw    = bv ? bv->d_cw    : col_entry->d_cw;
    const float * d_H_all = bv ? bv->d_H_all : col_entry->d_H_all;
    const float * d_U_blk = bv ? bv->d_U_blk : col_entry->d_U_blk;
    const float * d_D_blk = bv ? bv->d_D_blk : col_entry->d_D_blk;
    const float * d_U     = bv ? bv->d_U     : col_entry->d_U;
    float * d_E = nullptr, * d_Yfull = nullptr, * d_blk_buf = nullptr, * d_sc_fb = nullptr;
    double * d_num = nullptr, * d_den = nullptr;
    uint8_t * d_w = nullptr;
    float * d_yblk = nullptr;

    if (want_timing) {
        if (!c.ev0) { if (!cu_ok(cudaEventCreate(&c.ev0)) || !cu_ok(cudaEventCreate(&c.ev1))) goto done; }
        cudaEventRecord(c.ev0, stream);
    }

    {
        const size_t x_bytes = n_x_elems * sizeof(float);
        const size_t sc_bytes = n_sc_elems * sizeof(float);
        const size_t w_bytes = dst_nbytes;
        const size_t blk_bytes = (size_t) M * (size_t) B_blk * sizeof(float);
        const size_t dbl_sc_bytes = n_sc_elems * sizeof(double);

        if (!c.ensure_slot(c.s_x, x_bytes, true, true) ||
            !c.ensure_slot(c.s_sc, sc_bytes, true, true) ||
            (!d_dst_out && !c.ensure_slot(c.s_w, w_bytes, true, true))) {
            rc = -10; goto done;
        }
        if (has_h_ldlq) {
            if (!c.ensure_slot(c.s_Yfull, x_bytes, true, true) ||
                !c.ensure_slot(c.s_blk_buf, blk_bytes, true, true) ||
                !c.ensure_slot(c.s_sc_fb, sc_bytes, true, true) ||
                !c.ensure_slot(c.s_num, dbl_sc_bytes, true, true) ||
                !c.ensure_slot(c.s_den, dbl_sc_bytes, true, true) ||
                !c.ensure_slot(c.s_yblk, blk_bytes, true, true) ||
                (has_full_U && !c.ensure_slot(c.s_E, x_bytes, true, true))) {
                rc = -10; goto done;
            }
        }
        if (use_gpu_rot) {
            if (!c.ensure_slot(c.s_W_in_tmp, x_bytes, true, true) ||
                (pis_host && !c.ensure_slot(c.s_pis_tmp, (size_t) K * sizeof(float), true, true))) {
                rc = -10; goto done;
            }
        }
    }

    d_x = reinterpret_cast<float *>(c.s_x.ptr);
    d_sc = reinterpret_cast<float *>(c.s_sc.ptr);
    d_w = d_dst_out ? d_dst_out : reinterpret_cast<uint8_t *>(c.s_w.ptr);
    if (has_h_ldlq) {
        d_Yfull = reinterpret_cast<float *>(c.s_Yfull.ptr);
        d_blk_buf = reinterpret_cast<float *>(c.s_blk_buf.ptr);
        d_sc_fb = reinterpret_cast<float *>(c.s_sc_fb.ptr);
        d_num = reinterpret_cast<double *>(c.s_num.ptr);
        d_den = reinterpret_cast<double *>(c.s_den.ptr);
        d_yblk = reinterpret_cast<float *>(c.s_yblk.ptr);
        if (has_full_U) d_E = reinterpret_cast<float *>(c.s_E.ptr);
    }

    if (!cu_ok(cudaMemsetAsync(d_w, 0, dst_nbytes, stream))) goto done;

    if (d_W_in) {
        const dim3 rot_g((unsigned) (K / 256), (unsigned) std::min<int64_t>(M, 65535));
        k_aitvl_rot256<<<rot_g, 256, 0, stream>>>(d_W_in, d_x, (int) M, (int) K, nullptr);
        if (!cu_ok(cudaGetLastError())) goto done;
        const dim3 sc_g((unsigned) n_seg, (unsigned) std::min<int64_t>(M, 65535));
        k_aitvl_init_scales<<<sc_g, 256, 0, stream>>>(d_x, d_cw, d_sc, (int) M, (int) K, n_seg, type == GGML_TYPE_AIT25V, def_unit, b_exp_rows, b_cw_stride);
        if (!cu_ok(cudaGetLastError())) goto done;
    } else if (use_gpu_rot) {
        float * d_W_tmp = reinterpret_cast<float *>(c.s_W_in_tmp.ptr);
        float * d_pis_tmp = pis_host ? reinterpret_cast<float *>(c.s_pis_tmp.ptr) : nullptr;
        need_final_sync = true;
        if (!cu_ok(cudaMemcpyAsync(d_W_tmp, W_host, n_x_elems * sizeof(float), cudaMemcpyHostToDevice, stream))) goto done;
        if (d_pis_tmp && !cu_ok(cudaMemcpyAsync(d_pis_tmp, pis_host, (size_t) K * sizeof(float), cudaMemcpyHostToDevice, stream))) goto done;
        const dim3 rot_g((unsigned) (K / 256), (unsigned) std::min<int64_t>(M, 65535));
        k_aitvl_rot256<<<rot_g, 256, 0, stream>>>(d_W_tmp, d_x, (int) M, (int) K, d_pis_tmp);
        if (!cu_ok(cudaGetLastError())) goto done;
        const dim3 sc_g((unsigned) n_seg, (unsigned) std::min<int64_t>(M, 65535));
        k_aitvl_init_scales<<<sc_g, 256, 0, stream>>>(d_x, d_cw, d_sc, (int) M, (int) K, n_seg, type == GGML_TYPE_AIT25V, def_unit, b_exp_rows, b_cw_stride);
        if (!cu_ok(cudaGetLastError())) goto done;
    } else {
        need_final_sync = true;
        if (!cu_ok(cudaMemcpyAsync(d_x, x_rot.data(), n_x_elems * sizeof(float), cudaMemcpyHostToDevice, stream)) ||
            !cu_ok(cudaMemcpyAsync(d_sc, d_init.data(), n_sc_elems * sizeof(float), cudaMemcpyHostToDevice, stream))) {
            goto done;
        }
    }
    if (has_h_ldlq) {
        if (!cu_ok(cudaMemcpyAsync(d_Yfull, d_x, n_x_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream)) ||
            !cu_ok(cudaMemcpyAsync(d_sc_fb, d_sc, n_sc_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream))) {
            goto done;
        }
        if (has_full_U && !cu_ok(cudaMemsetAsync(d_E, 0, n_x_elems * sizeof(float), stream))) {
            goto done;
        }
    }

    {
        auto h_blk_ptr = [&](int blk) -> const float * { return d_H_all + (size_t) blk * h_blk_floats; };
        const bool par_enc = aitvl_par_enc_enabled();
        const AitvlDeviceProps dprops = aitvl_get_dev_props_cached(cur_dev);
        const int sms = dprops.sms;
        const int coop_ok = dprops.coop_ok;

        auto scratch_budget = [&](size_t cap_bytes) -> size_t {
            return c.vram_budget_with_reusable(cap_bytes, c.s_scratch.cap);
        };

        auto launch_h_refine_all = [&](const float * d_Ymat, int n_sweeps) -> bool {
            if (bv && bv->stats) {
                bv->stats->refine_grid = (int) M * n_blk_h;
            }
            if (fmt_id == 0) {
                const int n_even = (n_blk_h + 1) / 2;
                const int n_odd  = n_blk_h / 2;
                k_ait175v_h_refine_blk<<<(int) M * n_even, 256, 0, stream>>>(d_Ymat, d_H_all, d_sc, d_w, (int) M, (int) K, -2, n_sweeps, (int) K, early_exit, b_exp_rows, b_h_stride);
                if (!cu_ok(cudaGetLastError())) return false;
                if (n_odd > 0) {
                    k_ait175v_h_refine_blk<<<(int) M * n_odd, 256, 0, stream>>>(d_Ymat, d_H_all, d_sc, d_w, (int) M, (int) K, -3, n_sweeps, (int) K, early_exit, b_exp_rows, b_h_stride);
                    if (!cu_ok(cudaGetLastError())) return false;
                }
                return true;
            }
            if (fmt_id == 7 && ait25v2_skip_href()) return true;
            const int grid = (int) M * n_blk_h;
            if (fmt_id == 1) {
                k_ait2v_h_refine_blk<<<grid, 256, 0, stream>>>(d_Ymat, d_H_all, d_sc, d_w, (int) M, (int) K, -1, n_sweeps, (int) K, early_exit, b_exp_rows, b_h_stride);
            } else if (fmt_id == 2) {
                if (B_blk == 512) k_ait25v_h_refine_blk<512><<<grid, 256, 0, stream>>>(d_Ymat, d_H_all, d_sc, d_w, (int) M, (int) K, -1, n_seg, n_sweeps, (int) K, early_exit, b_exp_rows, b_h_stride);
                else              k_ait25v_h_refine_blk<256><<<grid, 256, 0, stream>>>(d_Ymat, d_H_all, d_sc, d_w, (int) M, (int) K, -1, n_seg, n_sweeps, (int) K, early_exit, b_exp_rows, b_h_stride);
            } else if (fmt_id == 3) {
                if (B_blk == 512) k_ait3v_h_refine_blk<512><<<grid, 256, 0, stream>>>(d_Ymat, d_H_all, d_sc, d_w, (int) M, (int) K, -1, n_sweeps, (int) K, early_exit, b_exp_rows, b_h_stride);
                else              k_ait3v_h_refine_blk<256><<<grid, 256, 0, stream>>>(d_Ymat, d_H_all, d_sc, d_w, (int) M, (int) K, -1, n_sweeps, (int) K, early_exit, b_exp_rows, b_h_stride);
            } else if (fmt_id == 5) {
                if (B_blk == 512) k_ait3v2_h_refine_blk<512><<<grid, 256, 0, stream>>>(d_Ymat, d_H_all, d_sc, d_w, (int) M, (int) K, -1, n_sweeps, (int) K, early_exit, b_exp_rows, b_h_stride);
                else              k_ait3v2_h_refine_blk<256><<<grid, 256, 0, stream>>>(d_Ymat, d_H_all, d_sc, d_w, (int) M, (int) K, -1, n_sweeps, (int) K, early_exit, b_exp_rows, b_h_stride);
            } else if (fmt_id == 6) {
                if (B_blk == 512) k_ait35v2_h_refine_blk<512><<<grid, 256, 0, stream>>>(d_Ymat, d_H_all, d_sc, d_w, (int) M, (int) K, -1, n_sweeps, (int) K, early_exit, b_exp_rows, b_h_stride);
                else              k_ait35v2_h_refine_blk<256><<<grid, 256, 0, stream>>>(d_Ymat, d_H_all, d_sc, d_w, (int) M, (int) K, -1, n_sweeps, (int) K, early_exit, b_exp_rows, b_h_stride);
            } else if (fmt_id == 7) {
                if (B_blk == 512) k_ait25v2_h_refine_blk<512><<<grid, 256, 0, stream>>>(d_Ymat, d_H_all, d_sc, d_w, (int) M, (int) K, -1, n_sweeps, (int) K, early_exit, b_exp_rows, b_h_stride);
                else              k_ait25v2_h_refine_blk<256><<<grid, 256, 0, stream>>>(d_Ymat, d_H_all, d_sc, d_w, (int) M, (int) K, -1, n_sweeps, (int) K, early_exit, b_exp_rows, b_h_stride);
            } else {
                if (B_blk == 512) k_ait35v_h_refine_blk<512><<<grid, 256, 0, stream>>>(d_Ymat, d_H_all, d_sc, d_w, (int) M, (int) K, -1, n_sweeps, (int) K, early_exit, b_exp_rows, b_h_stride);
                else              k_ait35v_h_refine_blk<256><<<grid, 256, 0, stream>>>(d_Ymat, d_H_all, d_sc, d_w, (int) M, (int) K, -1, n_sweeps, (int) K, early_exit, b_exp_rows, b_h_stride);
            }
            return cu_ok(cudaGetLastError());
        };
        auto launch_h_refine = [&](int blk, const float * d_Yb, int n_sweeps) -> bool {
            if (bv && bv->stats) {
                bv->stats->refine_grid = (int) M;
            }
            const float * d_H = h_blk_ptr(blk);
            if (fmt_id == 0) {
                k_ait175v_h_refine_blk<<<(int) M, 256, 0, stream>>>(d_Yb, d_H, d_sc, d_w, (int) M, (int) K, blk, n_sweeps, 0, early_exit, b_exp_rows, b_h_stride);
            } else if (fmt_id == 1) {
                k_ait2v_h_refine_blk<<<(int) M, 256, 0, stream>>>(d_Yb, d_H, d_sc, d_w, (int) M, (int) K, blk, n_sweeps, 0, early_exit, b_exp_rows, b_h_stride);
            } else if (fmt_id == 2) {
                if (B_blk == 512) k_ait25v_h_refine_blk<512><<<(int) M, 256, 0, stream>>>(d_Yb, d_H, d_sc, d_w, (int) M, (int) K, blk, n_seg, n_sweeps, 0, early_exit, b_exp_rows, b_h_stride);
                else              k_ait25v_h_refine_blk<256><<<(int) M, 256, 0, stream>>>(d_Yb, d_H, d_sc, d_w, (int) M, (int) K, blk, n_seg, n_sweeps, 0, early_exit, b_exp_rows, b_h_stride);
            } else if (fmt_id == 3) {
                if (B_blk == 512) k_ait3v_h_refine_blk<512><<<(int) M, 256, 0, stream>>>(d_Yb, d_H, d_sc, d_w, (int) M, (int) K, blk, n_sweeps, 0, early_exit, b_exp_rows, b_h_stride);
                else              k_ait3v_h_refine_blk<256><<<(int) M, 256, 0, stream>>>(d_Yb, d_H, d_sc, d_w, (int) M, (int) K, blk, n_sweeps, 0, early_exit, b_exp_rows, b_h_stride);
            } else if (fmt_id == 5) {
                if (B_blk == 512) k_ait3v2_h_refine_blk<512><<<(int) M, 256, 0, stream>>>(d_Yb, d_H, d_sc, d_w, (int) M, (int) K, blk, n_sweeps, 0, early_exit, b_exp_rows, b_h_stride);
                else              k_ait3v2_h_refine_blk<256><<<(int) M, 256, 0, stream>>>(d_Yb, d_H, d_sc, d_w, (int) M, (int) K, blk, n_sweeps, 0, early_exit, b_exp_rows, b_h_stride);
            } else if (fmt_id == 6) {
                if (B_blk == 512) k_ait35v2_h_refine_blk<512><<<(int) M, 256, 0, stream>>>(d_Yb, d_H, d_sc, d_w, (int) M, (int) K, blk, n_sweeps, 0, early_exit, b_exp_rows, b_h_stride);
                else              k_ait35v2_h_refine_blk<256><<<(int) M, 256, 0, stream>>>(d_Yb, d_H, d_sc, d_w, (int) M, (int) K, blk, n_sweeps, 0, early_exit, b_exp_rows, b_h_stride);
            } else if (fmt_id == 7) {
                if (ait25v2_skip_href()) return true;
                if (B_blk == 512) k_ait25v2_h_refine_blk<512><<<(int) M, 256, 0, stream>>>(d_Yb, d_H, d_sc, d_w, (int) M, (int) K, blk, n_sweeps, 0, early_exit, b_exp_rows, b_h_stride);
                else              k_ait25v2_h_refine_blk<256><<<(int) M, 256, 0, stream>>>(d_Yb, d_H, d_sc, d_w, (int) M, (int) K, blk, n_sweeps, 0, early_exit, b_exp_rows, b_h_stride);
            } else {
                if (B_blk == 512) k_ait35v_h_refine_blk<512><<<(int) M, 256, 0, stream>>>(d_Yb, d_H, d_sc, d_w, (int) M, (int) K, blk, n_sweeps, 0, early_exit, b_exp_rows, b_h_stride);
                else              k_ait35v_h_refine_blk<256><<<(int) M, 256, 0, stream>>>(d_Yb, d_H, d_sc, d_w, (int) M, (int) K, blk, n_sweeps, 0, early_exit, b_exp_rows, b_h_stride);
            }
            return cu_ok(cudaGetLastError());
        };
        auto launch_dec_blk = [&](int blk, bool scaled) -> bool {
            if (bv && bv->stats) bv->stats->decode_grid = (int) M;
            if (fmt_id == 0) {
                k_aitvl_decode_blk<0, 256><<<(int) M, 256, 0, stream>>>(d_w, d_sc, d_blk_buf, (int) M, (int) K, blk, n_seg, scaled);
            } else if (fmt_id == 1) {
                k_aitvl_decode_blk<1, 256><<<(int) M, 256, 0, stream>>>(d_w, d_sc, d_blk_buf, (int) M, (int) K, blk, n_seg, scaled);
            } else if (fmt_id == 2) {
                if (B_blk == 512) k_aitvl_decode_blk<2, 512><<<(int) M, 256, 0, stream>>>(d_w, d_sc, d_blk_buf, (int) M, (int) K, blk, n_seg, scaled);
                else              k_aitvl_decode_blk<2, 256><<<(int) M, 256, 0, stream>>>(d_w, d_sc, d_blk_buf, (int) M, (int) K, blk, n_seg, scaled);
            } else if (fmt_id == 3) {
                if (B_blk == 512) k_aitvl_decode_blk<3, 512><<<(int) M, 256, 0, stream>>>(d_w, d_sc, d_blk_buf, (int) M, (int) K, blk, n_seg, scaled);
                else              k_aitvl_decode_blk<3, 256><<<(int) M, 256, 0, stream>>>(d_w, d_sc, d_blk_buf, (int) M, (int) K, blk, n_seg, scaled);
            } else if (fmt_id == 5) {
                if (B_blk == 512) k_aitvl_decode_blk<5, 512><<<(int) M, 256, 0, stream>>>(d_w, d_sc, d_blk_buf, (int) M, (int) K, blk, n_seg, scaled);
                else              k_aitvl_decode_blk<5, 256><<<(int) M, 256, 0, stream>>>(d_w, d_sc, d_blk_buf, (int) M, (int) K, blk, n_seg, scaled);
            } else if (fmt_id == 6) {
                if (B_blk == 512) k_aitvl_decode_blk<6, 512><<<(int) M, 256, 0, stream>>>(d_w, d_sc, d_blk_buf, (int) M, (int) K, blk, n_seg, scaled);
                else              k_aitvl_decode_blk<6, 256><<<(int) M, 256, 0, stream>>>(d_w, d_sc, d_blk_buf, (int) M, (int) K, blk, n_seg, scaled);
            } else if (fmt_id == 7) {
                if (B_blk == 512) k_aitvl_decode_blk<7, 512><<<(int) M, 256, 0, stream>>>(d_w, d_sc, d_blk_buf, (int) M, (int) K, blk, n_seg, scaled);
                else              k_aitvl_decode_blk<7, 256><<<(int) M, 256, 0, stream>>>(d_w, d_sc, d_blk_buf, (int) M, (int) K, blk, n_seg, scaled);
            } else {
                if (B_blk == 512) k_aitvl_decode_blk<4, 512><<<(int) M, 256, 0, stream>>>(d_w, d_sc, d_blk_buf, (int) M, (int) K, blk, n_seg, scaled);
                else              k_aitvl_decode_blk<4, 256><<<(int) M, 256, 0, stream>>>(d_w, d_sc, d_blk_buf, (int) M, (int) K, blk, n_seg, scaled);
            }
            return cu_ok(cudaGetLastError());
        };
        auto launch_init_encode = [&](int only_blk) -> bool {
            if (type == GGML_TYPE_AIT2V) {
                constexpr int M_BEAM = 256, T_PER_P = 4, ITERS_THR = 12;
                constexpr int NC = M_BEAM * T_PER_P;
                const size_t smem = (size_t) M_BEAM * (2 * 4 + 2 * 4) + (size_t) NC * (4 + 4 + 2 + 1);
                const int n_steps = (int) (K / 4);
                const size_t bp_per_row = (size_t) n_steps * M_BEAM * 3u;
                const size_t vram_budget = scratch_budget(SIZE_MAX);
                const int64_t max_rows = (bp_per_row > 0) ? (int64_t) (vram_budget / bp_per_row) : 16;
                int64_t chunk = std::max<int64_t>(16, std::min<int64_t>(M, max_rows & ~15LL));
                bool scr_ok = false;
                while (chunk >= 16) {
                    if (c.ensure_scratch_2((size_t) chunk * n_steps * M_BEAM * sizeof(uint16_t), reinterpret_cast<void **>(&c.d_bp_p),
                                           (size_t) chunk * n_steps * M_BEAM * sizeof(uint8_t),  reinterpret_cast<void **>(&c.d_bp_b))) {
                        scr_ok = true;
                        break;
                    }
                    if (chunk == 16) break;
                    chunk = std::max<int64_t>(16, (chunk / 2) & ~15LL);
                }
                if (scr_ok) {
                    if (par_enc) {
                        int max_bps_16 = 0, max_bps_8 = 0, max_bps_4 = 0;
                        if (coop_ok) {
                            max_bps_16 = aitvl_get_occ_cached(cur_dev, k_ait2v_enc_beam_coop<M_BEAM, T_PER_P, ITERS_THR, 16>, 256, 0);
                            max_bps_8  = aitvl_get_occ_cached(cur_dev, k_ait2v_enc_beam_coop<M_BEAM, T_PER_P, ITERS_THR, 8>,  256, 0);
                            max_bps_4  = aitvl_get_occ_cached(cur_dev, k_ait2v_enc_beam_coop<M_BEAM, T_PER_P, ITERS_THR, 4>,  256, 0);
                        }
                        const int cap16 = max_bps_16 * sms;
                        const int cap8  = max_bps_8  * sms;
                        const int cap4  = max_bps_4  * sms;
                        const auto align16 = [](size_t v) { return (v + 15u) & ~size_t(15u); };
                        const char * g_env = std::getenv("AMP_AIT2V_COOP_G");
                        const int g_req = (g_env && g_env[0] != '\0') ? std::atoi(g_env) : 0;
                        for (int64_t r0 = 0; r0 < M && rc == 0; r0 += chunk) {
                            const int nr_tot = (int) std::min<int64_t>(chunk, M - r0);
                            int G = 1;
                            if (coop_ok && !bv) {
                                if (g_req == 16 && cap16 >= 16) G = 16;
                                else if (g_req == 8 && cap8 >= 8) G = 8;
                                else if (g_req == 4 && cap4 >= 4) G = 4;
                                else if (g_req == 1) G = 1;
                                else if (nr_tot < sms) {
                                    if (cap8 >= nr_tot * 8) G = 8;
                                    else if (cap4 >= nr_tot * 4) G = 4;
                                    else if (cap8 >= 8) G = 8;
                                    else if (cap4 >= 4) G = 4;
                                }
                            }
                            const int max_res = (G == 16) ? cap16 : (G == 8) ? cap8 : (G == 4) ? cap4 : nr_tot;
                            int wave_rows = (G == 1) ? nr_tot : std::max(1, std::min(nr_tot, max_res / G));
                            if (G > 1 && wave_rows >= 16 && wave_rows < nr_tot) wave_rows &= ~15;
                            const size_t o_cc  = 0u;
                            const size_t o_cst = align16(o_cc  + (size_t) wave_rows * NC * sizeof(float));
                            const size_t o_cp  = align16(o_cst + (size_t) wave_rows * NC * sizeof(uint32_t));
                            const size_t o_cb  = align16(o_cp  + (size_t) wave_rows * NC * sizeof(uint16_t));
                            const size_t o_st  = align16(o_cb  + (size_t) wave_rows * NC * sizeof(uint8_t));
                            const size_t o_co  = align16(o_st  + (size_t) wave_rows * M_BEAM * sizeof(uint32_t));
                            const size_t o_bc  = align16(o_co  + (size_t) wave_rows * M_BEAM * sizeof(float));
                            const size_t o_bg  = align16(o_bc  + (size_t) wave_rows * sizeof(uint32_t));
                            const size_t ws_b  = align16(o_bg  + (size_t) wave_rows * sizeof(uint32_t));
                            if (G > 1 && !c.ensure_coop(ws_b)) { rc = -10; break; }
                            uint8_t * ws = reinterpret_cast<uint8_t *>(c.s_coop.ptr);
                            float    * d_cc  = ws ? reinterpret_cast<float    *>(ws + o_cc)  : nullptr;
                            uint32_t * d_cst = ws ? reinterpret_cast<uint32_t *>(ws + o_cst) : nullptr;
                            uint16_t * d_cp  = ws ? reinterpret_cast<uint16_t *>(ws + o_cp)  : nullptr;
                            uint8_t  * d_cb  = ws ? reinterpret_cast<uint8_t  *>(ws + o_cb)  : nullptr;
                            uint32_t * d_stc = ws ? reinterpret_cast<uint32_t *>(ws + o_st)  : nullptr;
                            float    * d_coc = ws ? reinterpret_cast<float    *>(ws + o_co)  : nullptr;
                            uint32_t * d_bc  = ws ? reinterpret_cast<uint32_t *>(ws + o_bc)  : nullptr;
                            uint32_t * d_bg  = ws ? reinterpret_cast<uint32_t *>(ws + o_bg)  : nullptr;
                            for (int w0 = 0; w0 < nr_tot && rc == 0; w0 += wave_rows) {
                                int nw = std::min(wave_rows, nr_tot - w0);
                                int row_off_w = (int) ((r0 + w0) & 15);
                                int K_arg = (int) K;
                                uint8_t * d_ws = d_w + (size_t) ((r0 + w0) / 16) * sb;
                                const float * xw = d_x + (size_t) (r0 + w0) * K;
                                const float * scw = d_sc + (r0 + w0);
                                if (G > 1) {
                                    std::lock_guard<std::mutex> coop_lk(g_coop_launch_mu);
                                    if (!cu_ok(cudaMemsetAsync(d_bc, 0, (size_t) nw * sizeof(uint32_t), stream)) ||
                                        !cu_ok(cudaMemsetAsync(d_bg, 0, (size_t) nw * sizeof(uint32_t), stream))) break;
                                    void * kfn = (G == 16)
                                        ? (void *) k_ait2v_enc_beam_coop<M_BEAM, T_PER_P, ITERS_THR, 16>
                                        : (G == 8)
                                        ? (void *) k_ait2v_enc_beam_coop<M_BEAM, T_PER_P, ITERS_THR, 8>
                                        : (void *) k_ait2v_enc_beam_coop<M_BEAM, T_PER_P, ITERS_THR, 4>;
                                    void * kargs[] = {
                                        (void *) &xw, (void *) &d_cw, (void *) &scw, (void *) &d_ws,
                                        (void *) &nw, (void *) &K_arg, (void *) &c.d_bp_p, (void *) &c.d_bp_b,
                                        (void *) &d_cc, (void *) &d_cst, (void *) &d_cp, (void *) &d_cb,
                                        (void *) &d_stc, (void *) &d_coc, (void *) &d_bc, (void *) &d_bg,
                                        (void *) &row_off_w
                                    };
                                    cudaError_t ce = cudaLaunchCooperativeKernel(kfn, dim3(nw * G), dim3(256), kargs, 0, stream);
                                    if (ce != cudaSuccess) {
                                        (void) cudaGetLastError();
                                        if (row_off_w == 0) {
                                            k_ait2v_enc_beam<M_BEAM, T_PER_P, ITERS_THR><<<nw, 256, smem, stream>>>(xw, d_cw, scw, d_ws, nw, K_arg, c.d_bp_p, c.d_bp_b);
                                        } else {
                                            k_ait2v_enc_beam_coop<M_BEAM, T_PER_P, ITERS_THR, 1><<<nw, 256, 0, stream>>>(xw, d_cw, scw, d_ws, nw, K_arg, c.d_bp_p, c.d_bp_b, d_cc, d_cst, d_cp, d_cb, d_stc, d_coc, d_bc, d_bg, row_off_w);
                                        }
                                    }
                                    if (!cu_ok(cudaGetLastError())) break;
                                    if (!aitvl_sync_stream(stream, legacy_sync, &c.stats)) { rc = -11; break; }
                                } else {
                                    if (bv && bv->stats) { bv->stats->active_blks = 1; bv->stats->beam_grid = nw; }
                                    k_ait2v_enc_beam<M_BEAM, T_PER_P, ITERS_THR><<<nw, 256, smem, stream>>>(xw, d_cw, scw, d_ws, nw, K_arg, c.d_bp_p, c.d_bp_b, (int) (r0 + w0), b_exp_rows, b_cw_stride);
                                    if (!cu_ok(cudaGetLastError())) break;
                                }
                            }
                            if (rc == 0 && sync_per_chunk && !aitvl_sync_stream(stream, legacy_sync, &c.stats)) { rc = -11; break; }
                        }
                    } else {
                        for (int64_t r0 = 0; r0 < M && rc == 0; r0 += chunk) {
                            const int nr = (int) std::min<int64_t>(chunk, M - r0);
                            uint8_t * d_ws = d_w + (size_t) (r0 / 16) * sb;
                            if (bv && bv->stats) { bv->stats->active_blks = 1; bv->stats->beam_grid = nr; }
                            k_ait2v_enc_beam<M_BEAM, T_PER_P, ITERS_THR><<<nr, 256, smem, stream>>>(
                                d_x + (size_t) r0 * K, d_cw, d_sc + r0, d_ws, nr, (int) K, c.d_bp_p, c.d_bp_b, (int) r0, b_exp_rows, b_cw_stride);
                            if (!cu_ok(cudaGetLastError())) break;
                            if (sync_per_chunk && !aitvl_sync_stream(stream, legacy_sync, &c.stats)) { rc = -11; break; }
                        }
                    }
                } else { rc = -10; }
            } else if (type == GGML_TYPE_AIT25V) {
                const int R = B_blk, n_blk = (int) (K / R), steps = R / 2;
                const int active_blks = (only_blk >= 0) ? 1 : n_blk;
                const size_t bp_per_row = (size_t) active_blks * (size_t) steps * 2048u;
                const size_t vram_budget = scratch_budget(SIZE_MAX);
                const int64_t max_rows = (bp_per_row > 0) ? (int64_t) (vram_budget / bp_per_row) : 16;
                int64_t chunk = std::max<int64_t>(16, std::min<int64_t>(M, max_rows & ~15LL));
                bool scr_ok = false;
                while (chunk >= 16) {
                    if (c.ensure_scratch_1((size_t) chunk * bp_per_row, reinterpret_cast<void **>(&c.d_bp))) {
                        scr_ok = true;
                        break;
                    }
                    if (chunk == 16) break;
                    chunk = std::max<int64_t>(16, (chunk / 2) & ~15LL);
                }
                if (scr_ok) {
                    for (int64_t r0 = 0; r0 < M && rc == 0; r0 += chunk) {
                        const int nr = (int) std::min<int64_t>(chunk, M - r0);
                        uint8_t * d_ws = d_w + (size_t) (r0 / 16) * sb;
                        if (bv && bv->stats) { bv->stats->active_blks = active_blks; bv->stats->beam_grid = nr * active_blks; }
                        if (R == 512) {
                            k_ait25v_enc_tb<512><<<nr * active_blks, 256, 0, stream>>>(d_Yfull ? d_Yfull + (size_t) r0 * K : d_x + (size_t) r0 * K, d_cw, d_sc + (size_t) r0 * n_seg, d_ws, c.d_bp, nr, (int) K, n_seg, only_blk, (int) r0, b_exp_rows, b_cw_stride);
                        } else {
                            k_ait25v_enc_tb<256><<<nr * active_blks, 256, 0, stream>>>(d_Yfull ? d_Yfull + (size_t) r0 * K : d_x + (size_t) r0 * K, d_cw, d_sc + (size_t) r0 * n_seg, d_ws, c.d_bp, nr, (int) K, n_seg, only_blk, (int) r0, b_exp_rows, b_cw_stride);
                        }
                        if (!cu_ok(cudaGetLastError())) break;
                        if (!par_enc && sync_per_chunk && !aitvl_sync_stream(stream, legacy_sync, &c.stats)) { rc = -11; break; }
                    }
                    if (rc == 0 && !has_h_ldlq) {
                        k_ait25v_refit_scales<<<(int) ((M * n_seg + 127) / 128), 128, 0, stream>>>(d_x, d_cw, d_sc, d_w, (int) M, (int) K, n_seg, b_exp_rows, b_cw_stride);
                        cu_ok(cudaGetLastError());
                    }
                } else { rc = -10; }
            } else if (type == GGML_TYPE_AIT3V) {
                constexpr int M_BEAM = 256, T_PER_P = 4, NC = M_BEAM * T_PER_P;
                const size_t smem = (size_t) M_BEAM * (2 * 4 + 2 * 4) + (size_t) NC * (4 + 4 + 2 + 1);
                const int R = B_blk, n_blk = (int) (K / R), n_steps = R / 4;
                const int active_blks = (only_blk >= 0) ? 1 : n_blk;
                const size_t bp_per_row = (size_t) active_blks * (size_t) n_steps * M_BEAM * 3u;
                const size_t vram_budget = scratch_budget(SIZE_MAX);
                const int64_t max_rows = (bp_per_row > 0) ? (int64_t) (vram_budget / bp_per_row) : 16;
                int64_t chunk = std::max<int64_t>(16, std::min<int64_t>(M, max_rows & ~15LL));
                bool scr_ok = false;
                while (chunk >= 16) {
                    if (c.ensure_scratch_2((size_t) chunk * active_blks * n_steps * M_BEAM * sizeof(uint16_t), reinterpret_cast<void **>(&c.d_bp_p),
                                           (size_t) chunk * active_blks * n_steps * M_BEAM * sizeof(uint8_t),  reinterpret_cast<void **>(&c.d_bp_b))) {
                        scr_ok = true;
                        break;
                    }
                    if (chunk == 16) break;
                    chunk = std::max<int64_t>(16, (chunk / 2) & ~15LL);
                }
                if (scr_ok) {
                    for (int64_t r0 = 0; r0 < M && rc == 0; r0 += chunk) {
                        const int nr = (int) std::min<int64_t>(chunk, M - r0);
                        uint8_t * d_ws = d_w + (size_t) (r0 / 16) * sb;
                        if (bv && bv->stats) { bv->stats->active_blks = active_blks; bv->stats->beam_grid = nr * active_blks; }
                        if (R == 512) {
                            k_ait3v_enc_tb<512, M_BEAM, T_PER_P><<<nr * active_blks, 256, smem, stream>>>(
                                d_Yfull ? d_Yfull + (size_t) r0 * K : d_x + (size_t) r0 * K, d_cw, d_sc + r0, d_ws, c.d_bp_p, c.d_bp_b, nr, (int) K, only_blk, (int) r0, b_exp_rows, b_cw_stride);
                        } else {
                            k_ait3v_enc_tb<256, M_BEAM, T_PER_P><<<nr * active_blks, 256, smem, stream>>>(
                                d_Yfull ? d_Yfull + (size_t) r0 * K : d_x + (size_t) r0 * K, d_cw, d_sc + r0, d_ws, c.d_bp_p, c.d_bp_b, nr, (int) K, only_blk, (int) r0, b_exp_rows, b_cw_stride);
                        }
                        if (!cu_ok(cudaGetLastError())) break;
                        if (!par_enc && sync_per_chunk && !aitvl_sync_stream(stream, legacy_sync, &c.stats)) { rc = -11; break; }
                    }
                    if (rc == 0 && !has_h_ldlq) {
                        k_ait3v_refit_scales<<<(int) ((M + 127) / 128), 128, 0, stream>>>(d_x, d_cw, d_sc, d_w, (int) M, (int) K, b_exp_rows, b_cw_stride);
                        cu_ok(cudaGetLastError());
                    }
                } else { rc = -10; }
            } else if (type == GGML_TYPE_AIT35V) {
                const int R = B_blk, n_blk = (int) (K / R), steps = R / 2;
                const int active_blks = (only_blk >= 0) ? 1 : n_blk;
                const size_t bp_per_row = (size_t) active_blks * (size_t) steps * 2048u;
                const size_t vram_budget = scratch_budget(SIZE_MAX);
                const int64_t max_rows = (bp_per_row > 0) ? (int64_t) (vram_budget / bp_per_row) : 16;
                int64_t chunk = std::max<int64_t>(16, std::min<int64_t>(M, max_rows & ~15LL));
                const int legacy_u2 = aitvl_legacy_fp16_u2() ? 1 : 0;
                bool scr_ok = false;
                while (chunk >= 16) {
                    if (c.ensure_scratch_1((size_t) chunk * bp_per_row, reinterpret_cast<void **>(&c.d_bp))) {
                        scr_ok = true;
                        break;
                    }
                    if (chunk == 16) break;
                    chunk = std::max<int64_t>(16, (chunk / 2) & ~15LL);
                }
                if (scr_ok) {
                    for (int64_t r0 = 0; r0 < M && rc == 0; r0 += chunk) {
                        const int nr = (int) std::min<int64_t>(chunk, M - r0);
                        uint8_t * d_ws = d_w + (size_t) (r0 / 16) * sb;
                        if (bv && bv->stats) { bv->stats->active_blks = active_blks; bv->stats->beam_grid = nr * active_blks; }
                        if (R == 512) {
                            k_ait35v_enc_tb<512><<<nr * active_blks, 256, 0, stream>>>(d_Yfull ? d_Yfull + (size_t) r0 * K : d_x + (size_t) r0 * K, d_cw, d_sc + r0, d_ws, c.d_bp, nr, (int) K, only_blk, legacy_u2, (int) r0, b_exp_rows, b_cw_stride);
                        } else {
                            k_ait35v_enc_tb<256><<<nr * active_blks, 256, 0, stream>>>(d_Yfull ? d_Yfull + (size_t) r0 * K : d_x + (size_t) r0 * K, d_cw, d_sc + r0, d_ws, c.d_bp, nr, (int) K, only_blk, legacy_u2, (int) r0, b_exp_rows, b_cw_stride);
                        }
                        if (!cu_ok(cudaGetLastError())) break;
                        if (!par_enc && sync_per_chunk && !aitvl_sync_stream(stream, legacy_sync, &c.stats)) { rc = -11; break; }
                    }
                    if (rc == 0 && !has_h_ldlq) {
                        k_ait35v_refit_scales<<<(int) ((M + 127) / 128), 128, 0, stream>>>(d_x, d_cw, d_sc, d_w, (int) M, (int) K, b_exp_rows, b_cw_stride);
                        cu_ok(cudaGetLastError());
                    }
                } else { rc = -10; }
            } else if (type == GGML_TYPE_AIT3V2 || type == GGML_TYPE_AIT35V2 || type == GGML_TYPE_AIT25V2) {
                const int R = B_blk, n_blk = (int) (K / R), steps = R / 2;
                const int legacy_u2  = aitvl_legacy_fp16_u2() ? 1 : 0;
                const int p1_half = aitvl_v2_p1_half(R);
                const int beam_w = aitvl_v2_beam_width();
                const bool use_v2_beam = par_enc && !aitvl_v2_exact_enabled() && (beam_w > 0);
                const bool use_v2_fast = par_enc && !aitvl_v2_exact_enabled() && (beam_w == 0);
                const int blk_start0 = (only_blk >= 0) ? only_blk : 0;
                const int blk_end0   = (only_blk >= 0) ? (only_blk + 1) : n_blk;
                const int blk_total  = blk_end0 - blk_start0;

                if (use_v2_beam) {
                    const int use_exact_tail = aitvl_v2_legacy_steer_enabled() ? 0 : 1;
                    const int n_close_arg = use_exact_tail ? aitvl_v2_nclose(R, steps) : 0;
                    const int o_bits = (type == GGML_TYPE_AIT3V2) ? (AIT3V2_L_BITS - 6)
                                     : (type == GGML_TYPE_AIT35V2) ? (AIT35V2_L_BITS - 7)
                                     : (AIT25V2_L_BITS - 5);
                    const size_t s_cnt = (size_t) 1u << o_bits;
                    const size_t bp_p_per_job = (size_t) steps * (size_t) beam_w * sizeof(uint16_t);
                    const size_t bp_s_per_job = (size_t) steps * (size_t) beam_w * sizeof(uint8_t);
                    const size_t tail_per_job = use_exact_tail ? ((size_t) n_close_arg * s_cnt * sizeof(uint8_t)) : 0u;
                    const size_t vbuf_per_job = use_exact_tail ? (2u * s_cnt * sizeof(float)) : 0u;
                    const size_t job_bytes = bp_p_per_job + bp_s_per_job + tail_per_job + vbuf_per_job;
                    int max_jobs = std::max(1, (int) (scratch_budget(SIZE_MAX) / job_bytes));
                    int blk_chunk = std::max(1, std::min(blk_total, max_jobs));
                    int row_chunk = std::max(1, std::min<int>((int) M, max_jobs / blk_chunk));
                    const float ctr_v = (type == GGML_TYPE_AIT3V2) ? AIT3V2_CENTRE : (type == GGML_TYPE_AIT35V2) ? AIT35V2_CENTRE : AIT25V2_CENTRE;
                    uint8_t * d_tb = nullptr;
                    float   * d_vb = nullptr;

                    #define LAUNCH_V2_BEAM_W(RING_K_V, L_V, K_V, KM_V, META_V, P1_V) \
                        do { \
                            if (beam_w <= 256)      k_aitv2_enc_tb_beam<RING_K_V, L_V, K_V, KM_V, META_V, P1_V,  256, 256><<<jobs, 256, 0, stream>>>(src_x, d_cw, d_sc, d_w, c.d_bp_p, c.d_bp_b, d_tb, d_vb, (int) M, (int) K, (int) r0, bs, bc, ctr_v, legacy_u2, n_close_arg, b_exp_rows, b_cw_stride); \
                            else if (beam_w <= 512) k_aitv2_enc_tb_beam<RING_K_V, L_V, K_V, KM_V, META_V, P1_V,  512, 256><<<jobs, 256, 0, stream>>>(src_x, d_cw, d_sc, d_w, c.d_bp_p, c.d_bp_b, d_tb, d_vb, (int) M, (int) K, (int) r0, bs, bc, ctr_v, legacy_u2, n_close_arg, b_exp_rows, b_cw_stride); \
                            else                    k_aitv2_enc_tb_beam<RING_K_V, L_V, K_V, KM_V, META_V, P1_V, 1024, 256><<<jobs, 256, 0, stream>>>(src_x, d_cw, d_sc, d_w, c.d_bp_p, c.d_bp_b, d_tb, d_vb, (int) M, (int) K, (int) r0, bs, bc, ctr_v, legacy_u2, n_close_arg, b_exp_rows, b_cw_stride); \
                        } while (0)

                    #define LAUNCH_V2_BEAM_P1(RING_K_V, L_V, K_V, KM_V, META_V) \
                        do { \
                            if (p1_half >= 128)     LAUNCH_V2_BEAM_W(RING_K_V, L_V, K_V, KM_V, META_V, 128); \
                            else if (p1_half >= 64) LAUNCH_V2_BEAM_W(RING_K_V, L_V, K_V, KM_V, META_V, 64); \
                            else                    LAUNCH_V2_BEAM_W(RING_K_V, L_V, K_V, KM_V, META_V, 32); \
                        } while (0)

                    bool scr_ok = false;
                    for (;;) {
                        const int alloc_jobs = row_chunk * blk_chunk;
                        if (c.ensure_scratch_4((size_t) alloc_jobs * bp_p_per_job, reinterpret_cast<void **>(&c.d_bp_p),
                                               (size_t) alloc_jobs * bp_s_per_job, reinterpret_cast<void **>(&c.d_bp_b),
                                               (size_t) alloc_jobs * tail_per_job, reinterpret_cast<void **>(&c.d_tail_b),
                                               (size_t) alloc_jobs * vbuf_per_job, reinterpret_cast<void **>(&c.d_vbuf))) {
                            scr_ok = true;
                            break;
                        }
                        if (row_chunk > 1)      row_chunk = std::max(1, row_chunk / 2);
                        else if (blk_chunk > 1) blk_chunk = std::max(1, blk_chunk / 2);
                        else break;
                    }
                    if (scr_ok) {
                        d_tb = use_exact_tail ? c.d_tail_b : nullptr;
                        d_vb = use_exact_tail ? c.d_vbuf   : nullptr;
                        const float * src_x = d_Yfull ? d_Yfull : d_x;
                        for (int64_t r0 = 0; r0 < M && rc == 0; r0 += row_chunk) {
                            const int nr = (int) std::min<int64_t>(row_chunk, M - r0);
                            for (int bs = blk_start0; bs < blk_end0 && rc == 0; bs += blk_chunk) {
                                const int bc = std::min(blk_chunk, blk_end0 - bs);
                                const int jobs = nr * bc;
                                if (bv && bv->stats) { bv->stats->active_blks = bc; bv->stats->beam_grid = jobs; }
                                if (type == GGML_TYPE_AIT3V2) {
                                    if (R == 512) LAUNCH_V2_BEAM_P1(512, AIT3V2_L_BITS, 6, AIT3V2_K_MULT, 32);
                                    else          LAUNCH_V2_BEAM_P1(256, AIT3V2_L_BITS, 6, AIT3V2_K_MULT, 32);
                                } else if (type == GGML_TYPE_AIT35V2) {
                                    if (R == 512) LAUNCH_V2_BEAM_P1(512, AIT35V2_L_BITS, 7, AIT35V2_K_MULT, 64);
                                    else          LAUNCH_V2_BEAM_P1(256, AIT35V2_L_BITS, 7, AIT35V2_K_MULT, 64);
                                } else {
                                    if (R == 512) LAUNCH_V2_BEAM_P1(512, AIT25V2_L_BITS, 5, AIT25V2_K_MULT, 64);
                                    else          LAUNCH_V2_BEAM_P1(256, AIT25V2_L_BITS, 5, AIT25V2_K_MULT, 64);
                                }
                                if (!cu_ok(cudaGetLastError())) break;
                            }
                        }
                        if (rc == 0 && !has_h_ldlq) {
                            if (type == GGML_TYPE_AIT3V2)       k_ait3v2_refit_scales<<<(int) ((M + 127) / 128), 128, 0, stream>>>(d_x, d_cw, d_sc, d_w, (int) M, (int) K, b_exp_rows, b_cw_stride);
                            else if (type == GGML_TYPE_AIT35V2) k_ait35v2_refit_scales<<<(int) ((M + 127) / 128), 128, 0, stream>>>(d_x, d_cw, d_sc, d_w, (int) M, (int) K, b_exp_rows, b_cw_stride);
                            else                                k_ait25v2_refit_scales<<<(int) ((M + 127) / 128), 128, 0, stream>>>(d_x, d_cw, d_sc, d_w, (int) M, (int) K, b_exp_rows, b_cw_stride);
                            cu_ok(cudaGetLastError());
                        }
                    } else { rc = -10; }
                    #undef LAUNCH_V2_BEAM_P1
                    #undef LAUNCH_V2_BEAM_W
                } else {
                    constexpr size_t S = 1u << 15; // 32768 for all 3 v2 formats
                    const size_t bp_per_job = (size_t) steps * S;
                    const size_t cost_per_job = 2u * S * sizeof(half);
                    const size_t job_bytes = bp_per_job + cost_per_job;
                    int max_jobs = std::max(1, (int) (scratch_budget(SIZE_MAX) / job_bytes));
                    int blk_chunk  = std::max(1, std::min(blk_total, max_jobs));
                    int row_chunk  = std::max(1, std::min<int>((int) M, max_jobs / blk_chunk));
                    const int g_req = aitvl_v2_coop_g_req();
                    const auto align16 = [](size_t v) { return (v + 15u) & ~size_t(15u); };

                    auto launch_v2_fast_fn = [&](auto fn_ptr, int jobs, int G, int M_a, int K_a, int r0_a, int bs_a, int bc_a, const float * src_x, float centre_a) -> bool {
                        if (G == 1) {
                            uint32_t * z_u = nullptr; int * z_i = nullptr;
                            fn_ptr<<<jobs, 512, 0, stream>>>(src_x, d_cw, d_sc, d_w, c.d_bp, c.d_cost, z_u, z_u, z_u, z_i, M_a, K_a, r0_a, bs_a, bc_a, centre_a, legacy_u2, b_exp_rows, b_cw_stride);
                            return cu_ok(cudaGetLastError());
                        }
                        if (!coop_ok) return false;
                        const int max_bps = aitvl_get_occ_cached(cur_dev, fn_ptr, 512, 0);
                        if (max_bps * sms < G) return false;
                        const int max_wave_jobs = std::max(1, (max_bps * sms) / G);
                        const int wave_jobs = std::min(jobs, max_wave_jobs);
                        const size_t o_bc = 0u;
                        const size_t o_bg = align16(o_bc + (size_t) wave_jobs * sizeof(uint32_t));
                        const size_t o_sm = align16(o_bg + (size_t) wave_jobs * sizeof(uint32_t));
                        const size_t o_an = align16(o_sm + (size_t) wave_jobs * (size_t) G * sizeof(uint32_t));
                        const size_t ws_b = align16(o_an + (size_t) wave_jobs * sizeof(int));
                        if (!c.ensure_coop(ws_b)) return false;
                        uint8_t * ws = reinterpret_cast<uint8_t *>(c.s_coop.ptr);
                        uint32_t * d_bc = reinterpret_cast<uint32_t *>(ws + o_bc);
                        uint32_t * d_bg = reinterpret_cast<uint32_t *>(ws + o_bg);
                        uint32_t * d_sm = reinterpret_cast<uint32_t *>(ws + o_sm);
                        int      * d_an = reinterpret_cast<int      *>(ws + o_an);
                        const int nr_a = jobs / bc_a;
                        const int w_rows = std::max(1, wave_jobs / bc_a);
                        const int w_blks = (wave_jobs >= bc_a) ? bc_a : wave_jobs;
                        for (int wr = 0; wr < nr_a; wr += w_rows) {
                            const int nr_w = std::min(w_rows, nr_a - wr);
                            for (int wb = 0; wb < bc_a; wb += w_blks) {
                                const int bc_w = std::min(w_blks, bc_a - wb);
                                const int nw_jobs = nr_w * bc_w;
                                if (bc_w != bc_a && nr_w > 1) return false;
                                std::lock_guard<std::mutex> coop_lk(g_coop_launch_mu);
                                if (!cu_ok(cudaMemsetAsync(d_bc, 0, (size_t) nw_jobs * sizeof(uint32_t), stream)) ||
                                    !cu_ok(cudaMemsetAsync(d_bg, 0, (size_t) nw_jobs * sizeof(uint32_t), stream))) {
                                    return false;
                                }
                                int r0_w = r0_a + wr;
                                int bs_w = bs_a + wb;
                                int bc_w_arg = bc_w;
                                uint8_t * bt_w = c.d_bp + (size_t) (wr * bc_a + wb) * bp_per_job;
                                half    * co_w = c.d_cost + (size_t) (wr * bc_a + wb) * (2u * S);
                                int z_exp = b_exp_rows, z_cws = b_cw_stride;
                                void * kargs[] = {
                                    (void *) &src_x, (void *) &d_cw, (void *) &d_sc, (void *) &d_w,
                                    (void *) &bt_w, (void *) &co_w, (void *) &d_bc, (void *) &d_bg,
                                    (void *) &d_sm, (void *) &d_an,
                                    (void *) &M_a, (void *) &K_a, (void *) &r0_w, (void *) &bs_w,
                                    (void *) &bc_w_arg, (void *) &centre_a, (void *) &legacy_u2,
                                    (void *) &z_exp, (void *) &z_cws
                                };
                                cudaError_t ce = cudaLaunchCooperativeKernel((void *) fn_ptr, dim3(nw_jobs * G), dim3(512), kargs, 0, stream);
                                if (ce != cudaSuccess) {
                                    (void) cudaGetLastError();
                                    return false;
                                }
                                if (!cu_ok(cudaGetLastError())) return false;
                                if (!aitvl_sync_stream(stream, legacy_sync, &c.stats)) { rc = -11; return false; }
                            }
                        }
                        return true;
                    };

                    auto dispatch_v2_fast = [&](int jobs, int M_a, int K_a, int r0_a, int bs_a, int bc_a, const float * src_x) -> bool {
                        int G = 1;
                        if (coop_ok && !bv) {
                            if (g_req == 16 || g_req == 8 || g_req == 4 || g_req == 1) G = g_req;
                            else if (jobs * 2 <= sms) G = 8;
                            else if (jobs < sms)      G = 4;
                        }
                        if (G > 1 && bc_a > 1 && jobs > (sms * 2) / G) G = 1;

                        #define TRY_V2_FAST(RING_K_V, L_V, K_V, KM_V, META_V, P1_V) \
                            do { \
                                const float ctr_v = (type == GGML_TYPE_AIT3V2) ? AIT3V2_CENTRE : (type == GGML_TYPE_AIT35V2) ? AIT35V2_CENTRE : AIT25V2_CENTRE; \
                                if (G == 16 && launch_v2_fast_fn(k_aitv2_enc_tb_fast<RING_K_V, L_V, K_V, KM_V, META_V, P1_V, 16, 512>, jobs, 16, M_a, K_a, r0_a, bs_a, bc_a, src_x, ctr_v)) return true; \
                                if (G >= 8  && launch_v2_fast_fn(k_aitv2_enc_tb_fast<RING_K_V, L_V, K_V, KM_V, META_V, P1_V,  8, 512>, jobs,  8, M_a, K_a, r0_a, bs_a, bc_a, src_x, ctr_v)) return true; \
                                if (G >= 4  && launch_v2_fast_fn(k_aitv2_enc_tb_fast<RING_K_V, L_V, K_V, KM_V, META_V, P1_V,  4, 512>, jobs,  4, M_a, K_a, r0_a, bs_a, bc_a, src_x, ctr_v)) return true; \
                                return launch_v2_fast_fn(k_aitv2_enc_tb_fast<RING_K_V, L_V, K_V, KM_V, META_V, P1_V, 1, 512>, jobs, 1, M_a, K_a, r0_a, bs_a, bc_a, src_x, ctr_v); \
                            } while (0)

                        #define TRY_V2_P1(RING_K_V, L_V, K_V, KM_V, META_V) \
                            do { \
                                if (p1_half >= 128) TRY_V2_FAST(RING_K_V, L_V, K_V, KM_V, META_V, 128); \
                                else if (p1_half >= 64) TRY_V2_FAST(RING_K_V, L_V, K_V, KM_V, META_V, 64); \
                                else TRY_V2_FAST(RING_K_V, L_V, K_V, KM_V, META_V, 32); \
                            } while (0)

                        if (type == GGML_TYPE_AIT3V2) {
                            if (R == 512) TRY_V2_P1(512, AIT3V2_L_BITS, 6, AIT3V2_K_MULT, 32);
                            else          TRY_V2_P1(256, AIT3V2_L_BITS, 6, AIT3V2_K_MULT, 32);
                        } else if (type == GGML_TYPE_AIT35V2) {
                            if (R == 512) TRY_V2_P1(512, AIT35V2_L_BITS, 7, AIT35V2_K_MULT, 64);
                            else          TRY_V2_P1(256, AIT35V2_L_BITS, 7, AIT35V2_K_MULT, 64);
                        } else {
                            if (R == 512) TRY_V2_P1(512, AIT25V2_L_BITS, 5, AIT25V2_K_MULT, 64);
                            else          TRY_V2_P1(256, AIT25V2_L_BITS, 5, AIT25V2_K_MULT, 64);
                        }
                        #undef TRY_V2_P1
                        #undef TRY_V2_FAST
                    };

                    bool scr_ok = false;
                    for (;;) {
                        const int alloc_jobs = row_chunk * blk_chunk;
                        if (c.ensure_scratch_2((size_t) alloc_jobs * bp_per_job,   reinterpret_cast<void **>(&c.d_bp),
                                               (size_t) alloc_jobs * cost_per_job, reinterpret_cast<void **>(&c.d_cost))) {
                            scr_ok = true;
                            break;
                        }
                        if (row_chunk > 1)      row_chunk = std::max(1, row_chunk / 2);
                        else if (blk_chunk > 1) blk_chunk = std::max(1, blk_chunk / 2);
                        else break;
                    }
                    if (scr_ok) {
                        const float * src_x = d_Yfull ? d_Yfull : d_x;
                        for (int64_t r0 = 0; r0 < M && rc == 0; r0 += row_chunk) {
                            const int nr = (int) std::min<int64_t>(row_chunk, M - r0);
                            for (int bs = blk_start0; bs < blk_end0 && rc == 0; bs += blk_chunk) {
                                const int bc = std::min(blk_chunk, blk_end0 - bs);
                                const int jobs = nr * bc;
                                if (bv && bv->stats) { bv->stats->active_blks = bc; bv->stats->beam_grid = jobs; }
                                if (use_v2_fast) {
                                    if (!dispatch_v2_fast(jobs, (int) M, (int) K, (int) r0, bs, bc, src_x)) break;
                                } else if (par_enc) {
                                    if (type == GGML_TYPE_AIT3V2) {
                                        if (R == 512) k_aitv2_enc_tb_warp<512, AIT3V2_L_BITS, 6, AIT3V2_K_MULT, 32><<<jobs, 256, 0, stream>>>(src_x, d_cw, d_sc, d_w, c.d_bp, c.d_cost, (int) M, (int) K, (int) r0, bs, bc, AIT3V2_CENTRE, legacy_u2, b_exp_rows, b_cw_stride);
                                        else          k_aitv2_enc_tb_warp<256, AIT3V2_L_BITS, 6, AIT3V2_K_MULT, 32><<<jobs, 256, 0, stream>>>(src_x, d_cw, d_sc, d_w, c.d_bp, c.d_cost, (int) M, (int) K, (int) r0, bs, bc, AIT3V2_CENTRE, legacy_u2, b_exp_rows, b_cw_stride);
                                    } else if (type == GGML_TYPE_AIT35V2) {
                                        if (R == 512) k_aitv2_enc_tb_warp<512, AIT35V2_L_BITS, 7, AIT35V2_K_MULT, 64><<<jobs, 256, 0, stream>>>(src_x, d_cw, d_sc, d_w, c.d_bp, c.d_cost, (int) M, (int) K, (int) r0, bs, bc, AIT35V2_CENTRE, legacy_u2, b_exp_rows, b_cw_stride);
                                        else          k_aitv2_enc_tb_warp<256, AIT35V2_L_BITS, 7, AIT35V2_K_MULT, 64><<<jobs, 256, 0, stream>>>(src_x, d_cw, d_sc, d_w, c.d_bp, c.d_cost, (int) M, (int) K, (int) r0, bs, bc, AIT35V2_CENTRE, legacy_u2, b_exp_rows, b_cw_stride);
                                    } else {
                                        if (R == 512) k_aitv2_enc_tb_warp<512, AIT25V2_L_BITS, 5, AIT25V2_K_MULT, 64><<<jobs, 256, 0, stream>>>(src_x, d_cw, d_sc, d_w, c.d_bp, c.d_cost, (int) M, (int) K, (int) r0, bs, bc, AIT25V2_CENTRE, legacy_u2, b_exp_rows, b_cw_stride);
                                        else          k_aitv2_enc_tb_warp<256, AIT25V2_L_BITS, 5, AIT25V2_K_MULT, 64><<<jobs, 256, 0, stream>>>(src_x, d_cw, d_sc, d_w, c.d_bp, c.d_cost, (int) M, (int) K, (int) r0, bs, bc, AIT25V2_CENTRE, legacy_u2, b_exp_rows, b_cw_stride);
                                    }
                                } else {
                                    if (type == GGML_TYPE_AIT3V2) {
                                        if (R == 512) k_ait3v2_enc_tb<512><<<jobs, 256, 0, stream>>>(src_x, d_cw, d_sc, d_w, c.d_bp, c.d_cost, (int) M, (int) K, (int) r0, bs, bc, legacy_u2, b_exp_rows, b_cw_stride);
                                        else          k_ait3v2_enc_tb<256><<<jobs, 256, 0, stream>>>(src_x, d_cw, d_sc, d_w, c.d_bp, c.d_cost, (int) M, (int) K, (int) r0, bs, bc, legacy_u2, b_exp_rows, b_cw_stride);
                                    } else if (type == GGML_TYPE_AIT35V2) {
                                        if (R == 512) k_ait35v2_enc_tb<512><<<jobs, 256, 0, stream>>>(src_x, d_cw, d_sc, d_w, c.d_bp, c.d_cost, (int) M, (int) K, (int) r0, bs, bc, legacy_u2, b_exp_rows, b_cw_stride);
                                        else          k_ait35v2_enc_tb<256><<<jobs, 256, 0, stream>>>(src_x, d_cw, d_sc, d_w, c.d_bp, c.d_cost, (int) M, (int) K, (int) r0, bs, bc, legacy_u2, b_exp_rows, b_cw_stride);
                                    } else {
                                        if (R == 512) k_ait25v2_enc_tb<512><<<jobs, 256, 0, stream>>>(src_x, d_cw, d_sc, d_w, c.d_bp, c.d_cost, (int) M, (int) K, (int) r0, bs, bc, legacy_u2, b_exp_rows, b_cw_stride);
                                        else          k_ait25v2_enc_tb<256><<<jobs, 256, 0, stream>>>(src_x, d_cw, d_sc, d_w, c.d_bp, c.d_cost, (int) M, (int) K, (int) r0, bs, bc, legacy_u2, b_exp_rows, b_cw_stride);
                                    }
                                }
                                if (!cu_ok(cudaGetLastError())) break;
                                if (!par_enc && sync_per_chunk && !aitvl_sync_stream(stream, legacy_sync, &c.stats)) { rc = -11; break; }
                            }
                        }
                        if (rc == 0 && !has_h_ldlq) {
                            if (type == GGML_TYPE_AIT3V2)       k_ait3v2_refit_scales<<<(int) ((M + 127) / 128), 128, 0, stream>>>(d_x, d_cw, d_sc, d_w, (int) M, (int) K, b_exp_rows, b_cw_stride);
                            else if (type == GGML_TYPE_AIT35V2) k_ait35v2_refit_scales<<<(int) ((M + 127) / 128), 128, 0, stream>>>(d_x, d_cw, d_sc, d_w, (int) M, (int) K, b_exp_rows, b_cw_stride);
                            else                                k_ait25v2_refit_scales<<<(int) ((M + 127) / 128), 128, 0, stream>>>(d_x, d_cw, d_sc, d_w, (int) M, (int) K, b_exp_rows, b_cw_stride);
                            cu_ok(cudaGetLastError());
                        }
                    } else { rc = -10; }
                }
            } else if (type == GGML_TYPE_AIT175V) {
                const size_t n_steps = (size_t) (K / 4);
                if (ait175v_use_exact_viterbi()) {
                    constexpr size_t S = 1u << (AIT175V_L_BITS - 3);
                    const size_t bp_per_row = n_steps * S;
                    const size_t dp_per_row = 2u * S * sizeof(float);
                    const size_t row_scratch = bp_per_row + dp_per_row;
                    const size_t budget = scratch_budget(2048ULL << 20);
                    if (row_scratch > budget && budget > 0) {
                        rc = -20;
                    } else {
                        const int64_t max_r = (budget > 0 && row_scratch > 0) ? (int64_t) (budget / row_scratch) : 1;
                        int64_t chunk = std::max<int64_t>(1, std::min<int64_t>(M, max_r));
                        bool scr_ok = false;
                        while (chunk >= 1) {
                            if (c.ensure_scratch_2((size_t) chunk * bp_per_row, reinterpret_cast<void **>(&c.d_bp),
                                                   (size_t) chunk * dp_per_row, reinterpret_cast<void **>(&c.d_dp))) {
                                scr_ok = true;
                                break;
                            }
                            if (chunk == 1) break;
                            chunk = std::max<int64_t>(1, chunk / 2);
                        }
                        if (scr_ok) {
                            for (int64_t r0 = 0; r0 < M && rc == 0; r0 += chunk) {
                                const int nr = (int) std::min<int64_t>(chunk, M - r0);
                                if (bv && bv->stats) { bv->stats->active_blks = 1; bv->stats->beam_grid = nr; }
                                k_ait175v_enc_lin<<<nr, 256, 0, stream>>>(d_x, d_cw, d_sc, d_w, c.d_bp, c.d_dp, (int) M, (int) K, (int) r0, b_exp_rows, b_cw_stride);
                                if (!cu_ok(cudaGetLastError())) break;
                                if (sync_per_chunk && !aitvl_sync_stream(stream, legacy_sync, &c.stats)) { rc = -11; break; }
                            }
                        } else { rc = -10; }
                    }
                } else {
                    const int m_beam = ait175v_resolve_beam_width();
                    if (m_beam >= 4096) {
                        const size_t bp_per_row = n_steps * (size_t) m_beam * sizeof(uint16_t);
                        const size_t sc_per_row = ait175v_wide_scratch_bytes(m_beam);
                        const size_t row_total  = bp_per_row + sc_per_row;
                        const size_t budget = scratch_budget(3072ULL << 20);
                        const int64_t max_rows = (row_total > 0) ? (int64_t) (budget / row_total) : 16;
                        int64_t chunk = std::max<int64_t>(16, std::min<int64_t>(M, max_rows & ~15LL));
                        bool scr_ok = false;
                        while (chunk >= 16) {
                            if (c.ensure_scratch_2((size_t) chunk * bp_per_row, reinterpret_cast<void **>(&c.d_bp_p),
                                                   (size_t) chunk * sc_per_row, reinterpret_cast<void **>(&c.d_bp))) {
                                scr_ok = true;
                                break;
                            }
                            if (chunk == 16) break;
                            chunk = std::max<int64_t>(16, (chunk / 2) & ~15LL);
                        }
                        if (scr_ok) {
                            for (int64_t r0 = 0; r0 < M && rc == 0; r0 += chunk) {
                                const int nr = (int) std::min<int64_t>(chunk, M - r0);
                                if (bv && bv->stats) { bv->stats->active_blks = 1; bv->stats->beam_grid = nr; }
                                if (m_beam == 4096) {
                                    k_ait175v_enc_beam_wide<4096, 14><<<nr, 256, 0, stream>>>(d_x, d_cw, d_sc, d_w, c.d_bp_p, c.d_bp, (int) M, (int) K, (int) r0, b_exp_rows, b_cw_stride);
                                } else {
                                    k_ait175v_enc_beam_wide<8192, 14><<<nr, 256, 0, stream>>>(d_x, d_cw, d_sc, d_w, c.d_bp_p, c.d_bp, (int) M, (int) K, (int) r0, b_exp_rows, b_cw_stride);
                                }
                                if (!cu_ok(cudaGetLastError())) break;
                                if (sync_per_chunk && !aitvl_sync_stream(stream, legacy_sync, &c.stats)) { rc = -11; break; }
                            }
                        } else { rc = -10; }
                    } else {
                        const size_t smem = ait175v_beam_smem_bytes(m_beam);
                        const size_t bp_per_row = n_steps * (size_t) m_beam * 3u;
                        const size_t budget = scratch_budget(SIZE_MAX);
                        const int64_t max_rows = (bp_per_row > 0) ? (int64_t) (budget / bp_per_row) : 16;
                        int64_t chunk = std::max<int64_t>(16, std::min<int64_t>(M, max_rows & ~15LL));
                        if (par_enc) {
                            if (m_beam == 1024) {
                                aitvl_ensure_func_max_smem_cached(cur_dev, k_ait175v_enc_beam_fast<1024, 4, 12>, (int) smem);
                            }
                            bool scr_ok = false;
                            while (chunk >= 16) {
                                if (c.ensure_scratch_2((size_t) chunk * n_steps * (size_t) m_beam * sizeof(uint16_t), reinterpret_cast<void **>(&c.d_bp_p),
                                                       (size_t) chunk * n_steps * (size_t) m_beam * sizeof(uint8_t),  reinterpret_cast<void **>(&c.d_bp_b))) {
                                    scr_ok = true;
                                    break;
                                }
                                if (chunk == 16) break;
                                chunk = std::max<int64_t>(16, (chunk / 2) & ~15LL);
                            }
                            if (scr_ok) {
                                const int n_blk_175 = (int) (K / 256);
                                for (int64_t r0 = 0; r0 < M && rc == 0; r0 += chunk) {
                                    const int nr = (int) std::min<int64_t>(chunk, M - r0);
                                    if (bv && bv->stats) { bv->stats->active_blks = 1; bv->stats->beam_grid = nr; }
                                    uint8_t * d_ws = d_w + (size_t) (r0 / 16) * sb;
                                    if (m_beam == 256) {
                                        k_ait175v_enc_beam_fast<256, 4, 12><<<nr, 256, smem, stream>>>(d_x + (size_t) r0 * K, d_cw, d_sc + r0, d_ws, c.d_bp_p, c.d_bp_b, nr, (int) K, (int) r0, b_exp_rows, b_cw_stride);
                                    } else if (m_beam == 1024) {
                                        k_ait175v_enc_beam_fast<1024, 4, 12><<<nr, 256, smem, stream>>>(d_x + (size_t) r0 * K, d_cw, d_sc + r0, d_ws, c.d_bp_p, c.d_bp_b, nr, (int) K, (int) r0, b_exp_rows, b_cw_stride);
                                    } else {
                                        k_ait175v_enc_beam_fast<512, 4, 12><<<nr, 256, smem, stream>>>(d_x + (size_t) r0 * K, d_cw, d_sc + r0, d_ws, c.d_bp_p, c.d_bp_b, nr, (int) K, (int) r0, b_exp_rows, b_cw_stride);
                                    }
                                    if (!cu_ok(cudaGetLastError())) break;
                                    k_ait175v_fill_fw<<<nr * n_blk_175, 64, 0, stream>>>(d_x + (size_t) r0 * K, d_sc + r0, d_ws, nr, (int) K);
                                    if (!cu_ok(cudaGetLastError())) break;
                                    k_ait175v_refit_scales<<<nr, 256, 0, stream>>>(d_x + (size_t) r0 * K, d_cw, d_sc + r0, d_ws, nr, (int) K, (int) r0, b_exp_rows, b_cw_stride);
                                    if (!cu_ok(cudaGetLastError())) break;
                                    if (sync_per_chunk && !aitvl_sync_stream(stream, legacy_sync, &c.stats)) { rc = -11; break; }
                                }
                            } else { rc = -10; }
                        } else {
                            if (m_beam == 1024) {
                                aitvl_ensure_func_max_smem_cached(cur_dev, k_ait175v_enc_beam<1024, 4, 12>, (int) smem);
                            }
                            bool scr_ok = false;
                            while (chunk >= 16) {
                                if (c.ensure_scratch_2((size_t) chunk * n_steps * (size_t) m_beam * sizeof(uint16_t), reinterpret_cast<void **>(&c.d_bp_p),
                                                       (size_t) chunk * n_steps * (size_t) m_beam * sizeof(uint8_t),  reinterpret_cast<void **>(&c.d_bp_b))) {
                                    scr_ok = true;
                                    break;
                                }
                                if (chunk == 16) break;
                                chunk = std::max<int64_t>(16, (chunk / 2) & ~15LL);
                            }
                            if (scr_ok) {
                                for (int64_t r0 = 0; r0 < M && rc == 0; r0 += chunk) {
                                    const int nr = (int) std::min<int64_t>(chunk, M - r0);
                                    if (bv && bv->stats) { bv->stats->active_blks = 1; bv->stats->beam_grid = nr; }
                                    if (m_beam == 256) {
                                        k_ait175v_enc_beam<256, 4, 12><<<nr, 256, smem, stream>>>(d_x, d_cw, d_sc, d_w, c.d_bp_p, c.d_bp_b, (int) M, (int) K, (int) r0, b_exp_rows, b_cw_stride);
                                    } else if (m_beam == 1024) {
                                        k_ait175v_enc_beam<1024, 4, 12><<<nr, 256, smem, stream>>>(d_x, d_cw, d_sc, d_w, c.d_bp_p, c.d_bp_b, (int) M, (int) K, (int) r0, b_exp_rows, b_cw_stride);
                                    } else {
                                        k_ait175v_enc_beam<512, 4, 12><<<nr, 256, smem, stream>>>(d_x, d_cw, d_sc, d_w, c.d_bp_p, c.d_bp_b, (int) M, (int) K, (int) r0, b_exp_rows, b_cw_stride);
                                    }
                                    if (!cu_ok(cudaGetLastError())) break;
                                    if (sync_per_chunk && !aitvl_sync_stream(stream, legacy_sync, &c.stats)) { rc = -11; break; }
                                }
                            } else { rc = -10; }
                        }
                    }
                }
            }
            return rc == 0;
        };

        if (!has_h_ldlq) {
            launch_init_encode(-1);
        } else {
            if (!is_ring_fmt || !has_full_U) {
                if (!launch_init_encode(-1)) { goto done; }
                if (!is_ring_fmt) {
                    k_aitvl_read_slab_scales<<<(int) ((M * n_seg + 127) / 128), 128, 0, stream>>>(d_w, d_sc, fmt_id, (int) M, (int) K, n_seg);
                    cu_ok(cudaGetLastError());
                }
            }

            const bool use_ait2v_intra_ldlq = (type == GGML_TYPE_AIT2V && has_h_ldlq && aitvl_shifted_beam_enabled() &&
                                               aitvl_intra_ldlq_enabled() && d_U_blk != nullptr && d_D_blk != nullptr);
            auto launch_ait2v_shifted_blk = [&](int blk) -> bool {
                const float * d_H = h_blk_ptr(blk);
                constexpr int M_BEAM = 256, T_PER_P = 4, ITERS_THR = 12;
                constexpr int NC = M_BEAM * T_PER_P;
                const size_t bp_per_row = 64u * M_BEAM * (use_ait2v_intra_ldlq ? 7u : 3u);
                const size_t vram_budget = scratch_budget(SIZE_MAX);
                const int64_t max_rows = (bp_per_row > 0) ? (int64_t) (vram_budget / bp_per_row) : 16;
                int64_t chunk = std::max<int64_t>(16, std::min<int64_t>(M, max_rows & ~15LL));
                bool scr_ok = false;
                while (chunk >= 16) {
                    if (c.ensure_scratch_3((size_t) chunk * 64u * M_BEAM * sizeof(uint16_t), reinterpret_cast<void **>(&c.d_bp_p),
                                           (size_t) chunk * 64u * M_BEAM * sizeof(uint8_t),  reinterpret_cast<void **>(&c.d_bp_b),
                                           use_ait2v_intra_ldlq ? ((size_t) chunk * 64u * M_BEAM * sizeof(uint32_t)) : 0u,
                                           reinterpret_cast<void **>(&c.d_bp_q))) {
                        scr_ok = true;
                        break;
                    }
                    if (chunk == 16) break;
                    chunk = std::max<int64_t>(16, (chunk / 2) & ~15LL);
                }
                if (!scr_ok) {
                    rc = -10;
                    return false;
                }
                if (use_ait2v_intra_ldlq) {
                    const size_t smem = (size_t) M_BEAM * (2 * 4 + 2 * 4) + (size_t) NC * (4 + 4 + 4 + 2 + 1);
                    const float * d_Ub = d_U_blk + (size_t) blk * h_blk_floats;
                    const float * d_Db = d_D_blk + (size_t) blk * (size_t) B_blk;
                    for (int64_t r0 = 0; r0 < M && rc == 0; r0 += chunk) {
                        const int nr = (int) std::min<int64_t>(chunk, M - r0);
                        k_ait2v_enc_blk_shifted_ldlq<M_BEAM, T_PER_P, ITERS_THR><<<nr, 256, smem, stream>>>(
                            d_yblk, d_H, d_Ub, d_Db, d_cw, d_sc, d_w, c.d_bp_p, c.d_bp_b, c.d_bp_q,
                            (int) M, (int) K, blk, (int) r0, b_exp_rows, b_cw_stride, b_h_stride, b_ub_stride, b_db_stride);
                        if (!cu_ok(cudaGetLastError())) return false;
                    }
                } else {
                    const size_t smem = (size_t) M_BEAM * (2 * 4 + 2 * 4) + (size_t) NC * (4 + 4 + 2 + 1);
                    for (int64_t r0 = 0; r0 < M && rc == 0; r0 += chunk) {
                        const int nr = (int) std::min<int64_t>(chunk, M - r0);
                        k_ait2v_enc_blk_shifted<M_BEAM, T_PER_P, ITERS_THR><<<nr, 256, smem, stream>>>(
                            d_yblk, d_H, d_cw, d_sc, d_w, c.d_bp_p, c.d_bp_b, (int) M, (int) K, blk, (int) r0, b_exp_rows, b_cw_stride, b_h_stride);
                        if (!cu_ok(cudaGetLastError())) return false;
                    }
                }
                return rc == 0;
            };

            if (par_enc && !has_full_U && !use_ait2v_intra_ldlq && n_blk_h > 1) {
                launch_h_refine_all(d_x, /*n_sweeps=*/6);
            } else {
                for (int blk = 0; blk < n_blk_h && rc == 0; ++blk) {
                    const int k0 = blk * B_blk;
                    if (has_full_U && blk > 0) {
                        if (bv) {
                            // Fixed deterministic summation order for byte-exact B=1 vs B=32 parity.
                            const dim3 fb_g((unsigned) ((B_blk + 15) / 16), (unsigned) ((b_exp_rows + 15) / 16), (unsigned) bv->B_cur);
                            const dim3 fb_b(16, 16);
                            k_aitvl_col_feedback_batch<<<fb_g, fb_b, 0, stream>>>(d_x, d_E, d_U, d_yblk, (int) M, (int) K, k0, B_blk, b_exp_rows, b_u_stride);
                            if (!cu_ok(cudaGetLastError())) break;
                        } else {
                            bool gemm_ok = false;
                            if (par_enc && c.ensure_cublas()) {
                                k_aitvl_copy_mat_to_blk<<<(unsigned) ((mb + 255) / 256), 256, 0, stream>>>(d_x, d_yblk, (int) M, (int) K, k0, B_blk);
                                const float alpha = 1.0f, beta = 1.0f;
                                cublasStatus_t st = cublasSgemm(
                                    c.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                    B_blk, (int) M, k0,
                                    &alpha, d_U + k0, (int) K, d_E, (int) K,
                                    &beta, d_yblk, B_blk);
                                gemm_ok = (st == CUBLAS_STATUS_SUCCESS) && cu_ok(cudaGetLastError());
                            }
                            if (!gemm_ok) {
                                const dim3 fb_g((unsigned) ((B_blk + 15) / 16), (unsigned) ((M + 15) / 16));
                                const dim3 fb_b(16, 16);
                                k_aitvl_col_feedback<<<fb_g, fb_b, 0, stream>>>(d_x, d_E, d_U, d_yblk, (int) M, (int) K, k0, B_blk);
                                if (!cu_ok(cudaGetLastError())) break;
                            }
                        }
                        k_aitvl_copy_blk_to_mat<<<(unsigned) ((mb + 255) / 256), 256, 0, stream>>>(d_yblk, d_Yfull, (int) M, (int) K, k0, B_blk);
                        if (!cu_ok(cudaGetLastError())) break;
                    } else {
                        k_aitvl_copy_mat_to_blk<<<(unsigned) ((mb + 255) / 256), 256, 0, stream>>>(d_x, d_yblk, (int) M, (int) K, k0, B_blk);
                        if (!cu_ok(cudaGetLastError())) break;
                    }

                    if (is_ring_fmt && has_full_U) {
                        if (!launch_init_encode(blk)) break;
                    } else if (!is_ring_fmt && (use_ait2v_intra_ldlq || (has_full_U && blk > 0 && aitvl_shifted_beam_enabled()))) {
                        if (type == GGML_TYPE_AIT2V) {
                            if (!launch_ait2v_shifted_blk(blk)) break;
                        } else if (type == GGML_TYPE_AIT175V && !ait175v_use_exact_viterbi()) {
                            const float * d_H = h_blk_ptr(blk);
                            const int m_req = ait175v_resolve_beam_width();
                            const int m_beam = (m_req >= 1024) ? 1024 : (m_req <= 256 ? 256 : 512);
                            const size_t smem = ait175v_beam_smem_bytes(m_beam);
                            const size_t bp_per_row = 64u * (size_t) m_beam * 3u;
                            const size_t vram_budget = scratch_budget(SIZE_MAX);
                            const int64_t max_rows = (bp_per_row > 0) ? (int64_t) (vram_budget / bp_per_row) : 16;
                            int64_t chunk = std::max<int64_t>(16, std::min<int64_t>(M, max_rows & ~15LL));
                            if (m_beam == 1024) {
                                aitvl_ensure_func_max_smem_cached(cur_dev, k_ait175v_enc_blk_shifted<1024, 4, 12>, (int) smem);
                            }
                            bool scr_ok = false;
                            while (chunk >= 16) {
                                if (c.ensure_scratch_2((size_t) chunk * 64u * (size_t) m_beam * sizeof(uint16_t), reinterpret_cast<void **>(&c.d_bp_p),
                                                       (size_t) chunk * 64u * (size_t) m_beam * sizeof(uint8_t),  reinterpret_cast<void **>(&c.d_bp_b))) {
                                    scr_ok = true;
                                    break;
                                }
                                if (chunk == 16) break;
                                chunk = std::max<int64_t>(16, (chunk / 2) & ~15LL);
                            }
                            if (scr_ok) {
                                for (int64_t r0 = 0; r0 < M && rc == 0; r0 += chunk) {
                                    const int nr = (int) std::min<int64_t>(chunk, M - r0);
                                    if (m_beam == 256) {
                                        k_ait175v_enc_blk_shifted<256, 4, 12><<<nr, 256, smem, stream>>>(
                                            d_yblk, d_H, d_cw, d_sc, d_w, c.d_bp_p, c.d_bp_b, (int) M, (int) K, blk, (int) r0, b_exp_rows, b_cw_stride, b_h_stride);
                                    } else if (m_beam == 1024) {
                                        k_ait175v_enc_blk_shifted<1024, 4, 12><<<nr, 256, smem, stream>>>(
                                            d_yblk, d_H, d_cw, d_sc, d_w, c.d_bp_p, c.d_bp_b, (int) M, (int) K, blk, (int) r0, b_exp_rows, b_cw_stride, b_h_stride);
                                    } else {
                                        k_ait175v_enc_blk_shifted<512, 4, 12><<<nr, 256, smem, stream>>>(
                                            d_yblk, d_H, d_cw, d_sc, d_w, c.d_bp_p, c.d_bp_b, (int) M, (int) K, blk, (int) r0, b_exp_rows, b_cw_stride, b_h_stride);
                                    }
                                    if (!cu_ok(cudaGetLastError())) break;
                                }
                            } else { rc = -10; }
                        }
                        if (rc != 0) break;
                    }

                    if (!launch_h_refine(blk, d_yblk, /*n_sweeps=*/6)) break;

                    if (has_full_U && blk + 1 < n_blk_h) {
                        if (!launch_dec_blk(blk, /*scaled=*/true)) break;
                        k_aitvl_store_err_blk<<<(unsigned) ((mb + 255) / 256), 256, 0, stream>>>(d_x, d_blk_buf, d_E, (int) M, (int) K, k0, B_blk);
                        if (!cu_ok(cudaGetLastError())) break;
                    }
                }
            }

            for (int pr = 0; pr < 2 && rc == 0; ++pr) {
                if (!cu_ok(cudaMemsetAsync(d_num, 0, n_sc_elems * sizeof(double), stream)) ||
                    !cu_ok(cudaMemsetAsync(d_den, 0, n_sc_elems * sizeof(double), stream))) break;
                for (int blk = 0; blk < n_blk_h && rc == 0; ++blk) {
                    const int k0 = blk * B_blk;
                    const int seg = (type == GGML_TYPE_AIT25V) ? (k0 / AIT25V_K_SEG) : 0;
                    if (!launch_dec_blk(blk, /*scaled=*/false)) break;
                    k_aitvl_copy_mat_to_blk<<<(unsigned) ((mb + 255) / 256), 256, 0, stream>>>(d_Yfull, d_yblk, (int) M, (int) K, k0, B_blk);
                    if (!cu_ok(cudaGetLastError())) break;
                    if (bv && bv->stats) bv->stats->scale_acc_grid = (int) M;
                    k_aitvl_h_scale_acc<<<(int) M, 256, 0, stream>>>(d_blk_buf, d_yblk, h_blk_ptr(blk), d_num, d_den, (int) M, B_blk, seg, n_seg, b_exp_rows, b_h_stride);
                    if (!cu_ok(cudaGetLastError())) break;
                }
                if (rc != 0) break;
                k_aitvl_write_h_scales<<<(int) ((M * n_seg + 127) / 128), 128, 0, stream>>>(d_num, d_den, d_sc_fb, d_sc, d_w, fmt_id, (int) M, (int) K, n_seg);
                if (!cu_ok(cudaGetLastError())) break;
                if (pr == 0) {
                    if (par_enc && !has_full_U && !use_ait2v_intra_ldlq && n_blk_h > 1) {
                        launch_h_refine_all(d_Yfull, /*n_sweeps=*/4);
                    } else {
                        for (int blk = 0; blk < n_blk_h && rc == 0; ++blk) {
                            const int k0 = blk * B_blk;
                            if (has_full_U && blk > 0) {
                                if (bv) {
                                    const dim3 fb_g((unsigned) ((B_blk + 15) / 16), (unsigned) ((b_exp_rows + 15) / 16), (unsigned) bv->B_cur);
                                    const dim3 fb_b(16, 16);
                                    k_aitvl_col_feedback_batch<<<fb_g, fb_b, 0, stream>>>(d_x, d_E, d_U, d_yblk, (int) M, (int) K, k0, B_blk, b_exp_rows, b_u_stride);
                                    if (!cu_ok(cudaGetLastError())) break;
                                } else {
                                    bool gemm_ok = false;
                                    if (par_enc && c.ensure_cublas()) {
                                        k_aitvl_copy_mat_to_blk<<<(unsigned) ((mb + 255) / 256), 256, 0, stream>>>(d_x, d_yblk, (int) M, (int) K, k0, B_blk);
                                        const float alpha = 1.0f, beta = 1.0f;
                                        cublasStatus_t st = cublasSgemm(
                                            c.cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                                            B_blk, (int) M, k0,
                                            &alpha, d_U + k0, (int) K, d_E, (int) K,
                                            &beta, d_yblk, B_blk);
                                        gemm_ok = (st == CUBLAS_STATUS_SUCCESS) && cu_ok(cudaGetLastError());
                                    }
                                    if (!gemm_ok) {
                                        const dim3 fb_g((unsigned) ((B_blk + 15) / 16), (unsigned) ((M + 15) / 16));
                                        const dim3 fb_b(16, 16);
                                        k_aitvl_col_feedback<<<fb_g, fb_b, 0, stream>>>(d_x, d_E, d_U, d_yblk, (int) M, (int) K, k0, B_blk);
                                        if (!cu_ok(cudaGetLastError())) break;
                                    }
                                }
                                k_aitvl_copy_blk_to_mat<<<(unsigned) ((mb + 255) / 256), 256, 0, stream>>>(d_yblk, d_Yfull, (int) M, (int) K, k0, B_blk);
                                if (!cu_ok(cudaGetLastError())) break;
                            } else {
                                k_aitvl_copy_mat_to_blk<<<(unsigned) ((mb + 255) / 256), 256, 0, stream>>>(d_Yfull, d_yblk, (int) M, (int) K, k0, B_blk);
                                if (!cu_ok(cudaGetLastError())) break;
                            }
                            if (use_ait2v_intra_ldlq) {
                                if (!launch_ait2v_shifted_blk(blk)) break;
                            }
                            if (!launch_h_refine(blk, d_yblk, /*n_sweeps=*/4)) break;
                            if (has_full_U && blk + 1 < n_blk_h) {
                                if (!launch_dec_blk(blk, /*scaled=*/true)) break;
                                k_aitvl_store_err_blk<<<(unsigned) ((mb + 255) / 256), 256, 0, stream>>>(d_x, d_blk_buf, d_E, (int) M, (int) K, k0, B_blk);
                                if (!cu_ok(cudaGetLastError())) break;
                            }
                        }
                    }
                }
            }
        }
    }

    if (rc == 0 && !d_dst_out) {
        need_final_sync = true;
        cu_ok(cudaMemcpyAsync(dst_host, d_w, dst_nbytes, cudaMemcpyDeviceToHost, stream));
    }

done:
    if (want_timing && c.ev0 && c.ev1) {
        cudaError_t er = cudaEventRecord(c.ev1, stream);
        cudaError_t es = (er == cudaSuccess) ? cudaEventSynchronize(c.ev1) : er;
        c.stats.sync_count++;
        if (es != cudaSuccess) {
            (void) cudaGetLastError();
            if (rc == 0) rc = (es == cudaErrorMemoryAllocation) ? -10 : -11;
        } else {
            cudaEventElapsedTime(elapsed_ms, c.ev0, c.ev1);
        }
    } else if (need_final_sync) {
        if (!aitvl_sync_stream(stream, legacy_sync, &c.stats) && rc == 0) rc = -11;
    }
    return rc;
}

int aitvl_cuda_encode_tensor_ex_ctx(
        AitvlEncCtx * ctx,
        ggml_type type,
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms) {
    if (!aitvl_enc_ctx_enabled()) {
        AitvlEncCache legacy_cache;
        legacy_cache.legacy_mode = true;
        cudaGetDevice(&legacy_cache.dev);
        return aitvl_cuda_encode_tensor_ex_impl(type, W_host, M, K, plan, pis_host, opts, dst_host, dst_nbytes, elapsed_ms, legacy_cache);
    }
    AitvlEncCtx * use = ctx ? ctx : aitvl_get_tls_ctx();
    if (!use) {
        AitvlEncCache legacy_cache;
        legacy_cache.legacy_mode = true;
        cudaGetDevice(&legacy_cache.dev);
        return aitvl_cuda_encode_tensor_ex_impl(type, W_host, M, K, plan, pis_host, opts, dst_host, dst_nbytes, elapsed_ms, legacy_cache);
    }
    return aitvl_cuda_encode_tensor_ex_impl(type, W_host, M, K, plan, pis_host, opts, dst_host, dst_nbytes, elapsed_ms, use->cache);
}

int aitvl_cuda_encode_tensor_ex(
        ggml_type type,
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms) {
    return aitvl_cuda_encode_tensor_ex_ctx(nullptr, type, W_host, M, K, plan, pis_host, opts, dst_host, dst_nbytes, elapsed_ms);
}

static int aitvl_cuda_encode_twosided_impl(
        AitvlEncCache & c,
        ggml_type type,
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * col_plan,
        const ai4_v3_row_hess_plan * row_plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms) {
    if (opts.sink_cap > 0.0f && !ai4_v3_format_supports_sink(type)) {
        fprintf(stderr, "[aitvl-cuda] ERROR: dead-column error sink requested (sink_cap=%g) on unsupported format %s\n",
                (double) opts.sink_cap, ggml_type_name(type));
        return -2;
    }
    if (!row_plan) {
        return aitvl_cuda_encode_tensor_ex_impl(type, W_host, M, K, col_plan, pis_host, opts, dst_host, dst_nbytes, elapsed_ms, c);
    }
    if (M <= 0 || row_plan->M != M || row_plan->U_O.size() < (size_t) M * (size_t) M) {
        fprintf(stderr, "[aitvl-cuda] ERROR: malformed non-null row_plan (plan->M=%lld expected=%lld U_O.size()=%zu need=%zu)\n",
                (long long) row_plan->M, (long long) M, row_plan->U_O.size(),
                (M > 0) ? (size_t) M * (size_t) M : (size_t) 0);
        return 3;
    }
    const size_t sb = ggml_aitvl_slab_nbytes(type, K);
    if (!W_host || !dst_host || sb == 0 || M <= 0 || (M % AITVL_SLAB_ROWS) != 0) return 1;
    if (dst_nbytes != (size_t) (M / AITVL_SLAB_ROWS) * sb) return 2;
    if (row_plan->U_O.size() < (size_t) M * (size_t) M) return 3;

    const int fmt_id = (type == GGML_TYPE_AIT175V) ? 0
                     : (type == GGML_TYPE_AIT2V)   ? 1
                     : (type == GGML_TYPE_AIT25V)  ? 2
                     : (type == GGML_TYPE_AIT3V)   ? 3
                     : (type == GGML_TYPE_AIT35V)  ? 4
                     : (type == GGML_TYPE_AIT3V2)  ? 5
                     : (type == GGML_TYPE_AIT35V2) ? 6
                     : (type == GGML_TYPE_AIT25V2) ? 7 : -1;
    if (fmt_id < 0) return -1;

    int cur_dev = 0;
    {
        const cudaError_t de = cudaGetDevice(&cur_dev);
        if (de != cudaSuccess) return (de == cudaErrorMemoryAllocation) ? -10 : -11;
    }
    if (!c.legacy_mode && cur_dev != c.dev) return -30;
    const cudaStream_t stream = c.stream;
    const bool legacy_sync = c.legacy_mode;

    const int64_t plan_br = std::max<int64_t>(AITVL_SLAB_ROWS, (row_plan->br / AITVL_SLAB_ROWS) * AITVL_SLAB_ROWS);
    int64_t max_br = plan_br;
    if (const char * eb = std::getenv("AMP_AITVL_MAX_BR")) {
        const int64_t v = std::atoll(eb);
        if (v >= AITVL_SLAB_ROWS) max_br = (std::min<int64_t>(256, v) / AITVL_SLAB_ROWS) * AITVL_SLAB_ROWS;
    }
    max_br = std::max<int64_t>(AITVL_SLAB_ROWS, std::min<int64_t>(256, std::min<int64_t>(max_br, M)));
    max_br = (max_br / AITVL_SLAB_ROWS) * AITVL_SLAB_ROWS;

    const bool allow_href = (std::getenv("AMP_AITVL_NO_HREFINE") == nullptr || std::atoi(std::getenv("AMP_AITVL_NO_HREFINE")) == 0);
    const bool has_h = allow_href && opts.use_ldlq && col_plan != nullptr && !col_plan->S_ch.empty();
    const int B_blk = (type == GGML_TYPE_AIT175V || type == GGML_TYPE_AIT2V) ? 256 : ggml_aitvl_ring_k(K);
    const int n_blk_h = (int) (K / B_blk);
    const int n_seg = (type == GGML_TYPE_AIT25V) ? ggml_ait25v_n_seg(K) : 1;
    const bool want_ait2v_intra_ldlq = (type == GGML_TYPE_AIT2V && aitvl_shifted_beam_enabled() && aitvl_intra_ldlq_enabled());

    // Resolve content-hashed read-only col_plan and row_plan once for the entire twosided call.
    AitvlActiveLaneGuard ts_lane_guard(cur_dev);
    const size_t est_col_plan_b = (col_plan ? (size_t) K * sizeof(float) : 0u)
        + (has_h ? (size_t) n_blk_h * (size_t) B_blk * (size_t) B_blk * sizeof(float) : 0u)
        + ((has_h && !col_plan->is_diag_only && (int64_t) col_plan->U_rot.size() == K * K && n_blk_h > 1)
           ? (size_t) K * (size_t) K * sizeof(float) : 0u);
    const size_t est_row_plan_b = (size_t) M * (size_t) M * sizeof(float);

    std::shared_ptr<const CachedColPlan> col_entry;
    std::shared_ptr<const CachedRowPlan> row_entry;
    if (!c.legacy_mode) {
        const AitvlColPlanKey ckey = aitvl_make_col_plan_key(cur_dev, K, B_blk, n_blk_h, col_plan, allow_href, opts.use_ldlq, want_ait2v_intra_ldlq);
        bool c_hit = false;
        std::shared_ptr<CachedColPlan> ctmp;
        int crc = aitvl_plan_get_or_build(g_col_plan_cache, cur_dev, ckey, est_col_plan_b, c_hit, ctmp, [&](std::shared_ptr<CachedColPlan> & built) {
            return aitvl_build_cached_col_plan(cur_dev, stream, legacy_sync, type, K, B_blk, n_blk_h, col_plan, allow_href, opts.use_ldlq, want_ait2v_intra_ldlq, built);
        });
        if (crc != 0) return crc;
        if (c_hit) c.stats.plan_cache_hits++;
        else       c.stats.plan_cache_misses++;
        col_entry = std::move(ctmp);

        const AitvlRowPlanKey rkey = aitvl_make_row_plan_key(cur_dev, M, row_plan);
        bool r_hit = false;
        std::shared_ptr<CachedRowPlan> rtmp;
        int rrc = aitvl_plan_get_or_build(g_row_plan_cache, cur_dev, rkey, est_row_plan_b, r_hit, rtmp, [&](std::shared_ptr<CachedRowPlan> & built) {
            return aitvl_build_cached_row_plan(cur_dev, stream, legacy_sync, M, row_plan, built);
        });
        if (rrc != 0) return rrc;
        if (r_hit) c.stats.uo_cache_hits++;
        else       c.stats.uo_cache_misses++;
        row_entry = std::move(rtmp);
    } else {
        std::shared_ptr<CachedColPlan> ctmp;
        int crc = aitvl_build_cached_col_plan(cur_dev, stream, legacy_sync, type, K, B_blk, n_blk_h, col_plan, allow_href, opts.use_ldlq, want_ait2v_intra_ldlq, ctmp);
        if (crc != 0) return crc;
        col_entry = std::move(ctmp);
        std::shared_ptr<CachedRowPlan> rtmp;
        int rrc = aitvl_build_cached_row_plan(cur_dev, stream, legacy_sync, M, row_plan, rtmp);
        if (rrc != 0) return rrc;
        row_entry = std::move(rtmp);
    }

    const size_t fixed_cache_b = col_entry->dev_bytes + row_entry->dev_bytes;
    const bool is_v2_fmt = (type == GGML_TYPE_AIT3V2 || type == GGML_TYPE_AIT35V2 || type == GGML_TYPE_AIT25V2);
    const size_t v2_min_scratch_b = is_v2_fmt
        ? ((size_t) (B_blk / 2) * 32768u + 2u * 32768u * sizeof(half))
        : 0u;
    const size_t per_row_cache_b = (size_t) K * sizeof(float) * (has_h ? 3u : 1u)
                                 + (has_h ? (size_t) B_blk * sizeof(float) * 2u : 0u)
                                 + (size_t) n_seg * (sizeof(float) * (has_h ? 2u : 1u) + sizeof(double) * (has_h ? 2u : 0u))
                                 + (size_t) K * sizeof(float)
                                 + aitvl_bp_bytes_per_row(type, K);
    const size_t mat_bytes = (size_t) M * (size_t) K * sizeof(float);
    const size_t pis_bytes = pis_host ? (size_t) K * sizeof(float) : 0u;
    const size_t min_qe_bytes = 2u * (size_t) AITVL_SLAB_ROWS * (size_t) K * sizeof(float);
    const size_t min_enc_bytes = v2_min_scratch_b + (size_t) AITVL_SLAB_ROWS * per_row_cache_b;
    const size_t owned_ts_b = c.s_ts_W_s.cap + c.s_ts_X.cap + c.s_ts_Q.cap + c.s_ts_E.cap + c.s_ts_dst.cap + c.s_ts_pis.cap + c.s_scratch.cap;

    const bool force_host_fallback = (std::getenv("AMP_AITVL_TWOSIDED_HOST_FALLBACK") != nullptr &&
                                      std::atoi(std::getenv("AMP_AITVL_TWOSIDED_HOST_FALLBACK")) != 0);

    if (!force_host_fallback) {
        const size_t avail_pre = c.vram_budget_with_reusable(SIZE_MAX, owned_ts_b);
        const size_t min_gpu_need = 2u * mat_bytes + dst_nbytes + pis_bytes + min_qe_bytes + min_enc_bytes;
        const bool try_gpu = (avail_pre >= min_gpu_need);
        if (!try_gpu && std::getenv("AMP_AITVL_DEBUG")) {
            fprintf(stderr, "[aitvl] twosided %s %lldx%lld: GPU-resident VRAM fallback (avail=%.1f MiB < need=%.1f MiB)\n",
                    ggml_type_name(type), (long long) M, (long long) K,
                    (double) avail_pre / (1024.0 * 1024.0), (double) min_gpu_need / (1024.0 * 1024.0));
        }

        if (try_gpu) {
            bool alloc_ok = c.ensure_slot(c.s_ts_W_s, mat_bytes, true, true) &&
                            c.ensure_slot(c.s_ts_X, mat_bytes, true, true) &&
                            c.ensure_slot(c.s_ts_dst, dst_nbytes, true, true) &&
                            (!pis_host || c.ensure_slot(c.s_ts_pis, pis_bytes, true, true));
            int64_t br = AITVL_SLAB_ROWS;
            if (alloc_ok) {
                const size_t avail_b = c.vram_budget_with_reusable(SIZE_MAX, c.s_ts_Q.cap + c.s_ts_E.cap + c.s_scratch.cap);
                const size_t per_row_tot_b = per_row_cache_b + 2u * (size_t) K * sizeof(float);
                const size_t reserve_fixed = is_v2_fmt ? (avail_b / 3u) : 0u;
                if (avail_b > reserve_fixed && per_row_tot_b > 0) {
                    const int64_t fit_rows = (int64_t) ((avail_b - reserve_fixed) / per_row_tot_b);
                    br = std::max<int64_t>(AITVL_SLAB_ROWS, std::min<int64_t>(max_br, (fit_rows / AITVL_SLAB_ROWS) * AITVL_SLAB_ROWS));
                }
                const size_t qe_bytes = (size_t) br * (size_t) K * sizeof(float);
                if (!c.ensure_slot(c.s_ts_Q, qe_bytes, true, true) || !c.ensure_slot(c.s_ts_E, qe_bytes, true, true)) {
                    br = AITVL_SLAB_ROWS;
                    const size_t min_qe = (size_t) br * (size_t) K * sizeof(float);
                    if (!c.ensure_slot(c.s_ts_Q, min_qe, true, true) || !c.ensure_slot(c.s_ts_E, min_qe, true, true)) {
                        alloc_ok = false;
                    }
                }
            }
            if (!alloc_ok) {
                (void) aitvl_sync_stream(stream, legacy_sync, &c.stats);
                {
                    std::lock_guard<std::mutex> lk(g_vram_alloc_mu);
                    c.free_ts_gpu_only_slots();
                }
                if (std::getenv("AMP_AITVL_DEBUG")) {
                    fprintf(stderr, "[aitvl] twosided %s %lldx%lld: GPU-resident alloc failed, falling back to host loop\n",
                            ggml_type_name(type), (long long) M, (long long) K);
                }
            } else {
                float * d_W_s = reinterpret_cast<float *>(c.s_ts_W_s.ptr);
                float * d_X   = reinterpret_cast<float *>(c.s_ts_X.ptr);
                float * d_Q   = reinterpret_cast<float *>(c.s_ts_Q.ptr);
                float * d_E   = reinterpret_cast<float *>(c.s_ts_E.ptr);
                float * d_pis = pis_host ? reinterpret_cast<float *>(c.s_ts_pis.ptr) : nullptr;
                uint8_t * d_dst = reinterpret_cast<uint8_t *>(c.s_ts_dst.ptr);
                const float * d_Uo = row_entry->d_Uo;

                if (std::getenv("AMP_AITVL_DEBUG")) {
                    fprintf(stderr, "[aitvl] twosided %s %lldx%lld: GPU-resident path max_br=%lld -> br=%lld\n",
                            ggml_type_name(type), (long long) M, (long long) K, (long long) max_br, (long long) br);
                }
                int rc = 0;
                auto ts_cu_ok = [&](cudaError_t e) {
                    if (e != cudaSuccess) {
                        rc = (e == cudaErrorMemoryAllocation) ? 10 : -11;
                        return false;
                    }
                    return true;
                };
                const bool want_timing = (elapsed_ms != nullptr);
                if (want_timing) {
                    if (!c.ev0) {
                        if (!ts_cu_ok(cudaEventCreate(&c.ev0)) || !ts_cu_ok(cudaEventCreate(&c.ev1))) {
                            if (c.ev0) { cudaEventDestroy(c.ev0); c.ev0 = nullptr; }
                            if (c.ev1) { cudaEventDestroy(c.ev1); c.ev1 = nullptr; }
                        }
                    }
                    if (rc == 0) (void) ts_cu_ok(cudaEventRecord(c.ev0, stream));
                }
                if (rc == 0) {
                    if (ts_cu_ok(cudaMemcpyAsync(d_W_s, W_host, mat_bytes, cudaMemcpyHostToDevice, stream))) {
                        (void) ts_cu_ok(cudaMemsetAsync(d_dst, 0, dst_nbytes, stream));
                    }
                }
                if (rc == 0 && pis_host) {
                    if (ts_cu_ok(cudaMemcpyAsync(d_pis, pis_host, pis_bytes, cudaMemcpyHostToDevice, stream))) {
                        const dim3 pg((unsigned) ((K + 255) / 256), (unsigned) std::min<int64_t>(M, 1024));
                        k_aitvl_inv_scale_cols<<<pg, 256, 0, stream>>>(d_W_s, d_pis, M, K);
                        (void) ts_cu_ok(cudaGetLastError());
                    }
                }
                if (rc == 0) {
                    (void) ts_cu_ok(cudaMemcpyAsync(d_X, d_W_s, mat_bytes, cudaMemcpyDeviceToDevice, stream));
                }

                const int64_t row_plan_br = (row_plan && row_plan->br > 0) ? row_plan->br : 0;
                for (int64_t r0 = 0; r0 < M && rc == 0; ) {
                    int64_t nr = std::min<int64_t>(br, M - r0);
                    if (row_plan_br >= AITVL_SLAB_ROWS) {
                        const int64_t to_blk_end = row_plan_br - (r0 % row_plan_br);
                        nr = std::min<int64_t>(nr, std::max<int64_t>(AITVL_SLAB_ROWS, to_blk_end));
                    }
                    const int64_t r_next = r0 + nr;
                    uint8_t * d_dst_blk = d_dst + (size_t) (r0 / AITVL_SLAB_ROWS) * sb;
                    ai4_v3_encode_opts sub_opts = opts;
                    if (opts.row_w && opts.row_w_len >= r0 + nr) {
                        sub_opts.row_w = opts.row_w + r0;
                        sub_opts.row_w_len = nr;
                    } else {
                        sub_opts.row_w = nullptr;
                        sub_opts.row_w_len = 0;
                    }
                    rc = aitvl_cuda_encode_tensor_ex_impl(
                            type, nullptr, nr, K, col_plan, nullptr, sub_opts,
                            nullptr, (size_t) (nr / AITVL_SLAB_ROWS) * sb, nullptr, c, col_entry,
                            d_X + (size_t) r0 * (size_t) K, d_dst_blk);
                    if (rc != 0 || r_next >= M) break;

                    if (!aitvl_launch_dequant_slabs(fmt_id, d_dst_blk, d_Q, (int) nr, (int) K, n_seg, stream)) {
                        rc = 12; break;
                    }
                    const size_t blk_elems = (size_t) nr * (size_t) K;
                    k_aitvl_sub_err<<<(unsigned) ((blk_elems + 255u) / 256u), 256, 0, stream>>>(
                            d_W_s + (size_t) r0 * (size_t) K, d_Q, d_E, blk_elems);
                    if (!ts_cu_ok(cudaGetLastError())) break;

                    const int64_t rem = M - r_next;
                    const dim3 grid((unsigned) ((K + 255) / 256), (unsigned) std::min<int64_t>(rem, 1024));
                    if (nr == AITVL_SLAB_ROWS) {
                        k_aitvl_row_feedback_t<AITVL_SLAB_ROWS><<<grid, 256, 0, stream>>>(
                                d_X + (size_t) r_next * (size_t) K,
                                d_Uo + (size_t) r0 * (size_t) M + (size_t) r_next,
                                d_E, M, K, nr, rem);
                    } else {
                        k_aitvl_row_feedback_t<0><<<grid, 256, 0, stream>>>(
                                d_X + (size_t) r_next * (size_t) K,
                                d_Uo + (size_t) r0 * (size_t) M + (size_t) r_next,
                                d_E, M, K, nr, rem);
                    }
                    if (!ts_cu_ok(cudaGetLastError())) break;
                    r0 += nr;
                }

                if (rc == 0) {
                    (void) ts_cu_ok(cudaMemcpyAsync(dst_host, d_dst, dst_nbytes, cudaMemcpyDeviceToHost, stream));
                }
                if (want_timing && c.ev0 && c.ev1) {
                    cudaError_t er = cudaEventRecord(c.ev1, stream);
                    cudaError_t es = (er == cudaSuccess) ? cudaEventSynchronize(c.ev1) : er;
                    c.stats.sync_count++;
                    if (es != cudaSuccess) {
                        (void) cudaGetLastError();
                        if (rc == 0) rc = -11;
                    } else {
                        cudaEventElapsedTime(elapsed_ms, c.ev0, c.ev1);
                    }
                } else {
                    if (!aitvl_sync_stream(stream, legacy_sync, &c.stats) && rc == 0) rc = -11;
                }
                if (rc == -10 || rc == -20) {
                    (void) cudaGetLastError();
                    if (std::getenv("AMP_AITVL_DEBUG")) {
                        fprintf(stderr, "[aitvl] twosided %s %lldx%lld: GPU-resident enc OOM (rc=%d), falling back to host loop\n",
                                ggml_type_name(type), (long long) M, (long long) K, rc);
                    }
                    // Free GPU-path-only buffers before entering host-loop fallback.
                    (void) aitvl_sync_stream(stream, legacy_sync, &c.stats);
                    std::lock_guard<std::mutex> lk(g_vram_alloc_mu);
                    c.free_ts_gpu_only_slots();
                } else {
                    return rc;
                }
            }
        }
    }

    // Host-loop fallback path
    std::vector<float> W_s((size_t) M * (size_t) K);
    for (int64_t r = 0; r < M; ++r) {
        const float * wr = W_host + (size_t) r * (size_t) K;
        float * xr = W_s.data() + (size_t) r * (size_t) K;
        for (int64_t col = 0; col < K; ++col) {
            xr[col] = pis_host ? wr[col] * ((pis_host[col] != 0.0f) ? (1.0f / pis_host[col]) : 1.0f) : wr[col];
        }
    }

    int rc = 0;
    float total_ms = 0.0f;
    std::vector<float> X_blk, Q;
    int64_t br = AITVL_SLAB_ROWS;
    if (!c.ensure_slot(c.s_ts_X, mat_bytes, true, true)) {
        rc = 10;
    } else {
        const size_t avail_b = c.vram_budget_with_reusable(SIZE_MAX, c.s_ts_E.cap + c.s_scratch.cap);
        const size_t per_row_host_b = per_row_cache_b + sb / AITVL_SLAB_ROWS;
        if (avail_b > fixed_cache_b && per_row_host_b > 0) {
            const int64_t fit_rows = (int64_t) ((avail_b - fixed_cache_b) / per_row_host_b);
            br = std::max<int64_t>(AITVL_SLAB_ROWS, std::min<int64_t>(max_br, (fit_rows / AITVL_SLAB_ROWS) * AITVL_SLAB_ROWS));
        } else {
            br = AITVL_SLAB_ROWS;
        }
        if (!c.ensure_slot(c.s_ts_E, (size_t) br * (size_t) K * sizeof(float), true, true)) {
            rc = 10;
        } else if (cudaMemcpyAsync(c.s_ts_X.ptr, W_s.data(), mat_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            rc = -11;
        }
    }
    float * d_X = reinterpret_cast<float *>(c.s_ts_X.ptr);
    float * d_E = reinterpret_cast<float *>(c.s_ts_E.ptr);
    const float * d_Uo = row_entry->d_Uo;
    const int64_t plan_br_host = (row_plan && row_plan->br > 0) ? row_plan->br : 0;
    for (int64_t r0 = 0; r0 < M && rc == 0; ) {
        int64_t nr = std::min<int64_t>(br, M - r0);
        if (plan_br_host >= AITVL_SLAB_ROWS) {
            const int64_t to_blk_end = plan_br_host - (r0 % plan_br_host);
            nr = std::min<int64_t>(nr, std::max<int64_t>(AITVL_SLAB_ROWS, to_blk_end));
        }
        const int64_t r_next = r0 + nr;
        uint8_t * dst_blk = dst_host + (size_t) (r0 / AITVL_SLAB_ROWS) * sb;
        X_blk.resize((size_t) nr * (size_t) K);
        if (cudaMemcpyAsync(X_blk.data(), d_X + (size_t) r0 * (size_t) K, X_blk.size() * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            !aitvl_sync_stream(stream, legacy_sync, &c.stats)) {
            rc = -11; break;
        }
        ai4_v3_encode_opts sub_opts = opts;
        if (opts.row_w && opts.row_w_len >= r0 + nr) {
            sub_opts.row_w = opts.row_w + r0;
            sub_opts.row_w_len = nr;
        } else {
            sub_opts.row_w = nullptr;
            sub_opts.row_w_len = 0;
        }
        float blk_ms = 0.0f;
        rc = aitvl_cuda_encode_tensor_ex_impl(type, X_blk.data(), nr, K, col_plan, nullptr, sub_opts,
                                              dst_blk, (size_t) (nr / AITVL_SLAB_ROWS) * sb, &blk_ms, c, col_entry);
        total_ms += blk_ms;
        if (rc != 0 || r_next >= M) break;
        Q.resize((size_t) nr * (size_t) K);
        for (int64_t g = 0; g < nr / AITVL_SLAB_ROWS; ++g) {
            if (!ggml_aitvl_dequantize_slab(type, dst_blk, K, g, Q.data() + (size_t) g * AITVL_SLAB_ROWS * (size_t) K)) {
                rc = 12; break;
            }
        }
        if (rc != 0) break;
        const float * ws_blk = W_s.data() + (size_t) r0 * (size_t) K;
        for (size_t i = 0; i < Q.size(); ++i) Q[i] = ws_blk[i] - Q[i];
        if (cudaMemcpyAsync(d_E, Q.data(), Q.size() * sizeof(float), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            rc = -11; break;
        }
        const int64_t rem = M - r_next;
        const dim3 grid((unsigned) ((K + 255) / 256), (unsigned) std::min<int64_t>(rem, 1024));
        k_aitvl_row_feedback<<<grid, 256, 0, stream>>>(d_X + (size_t) r_next * K, d_Uo + (size_t) r0 * M + r_next, d_E, M, K, nr, rem);
        if (cudaGetLastError() != cudaSuccess) { rc = -11; break; }
        if (!aitvl_sync_stream(stream, legacy_sync, &c.stats)) { rc = -11; break; }
        r0 += nr;
    }
    (void) aitvl_sync_stream(stream, legacy_sync, &c.stats);
    if (elapsed_ms) *elapsed_ms = total_ms;
    return rc;
}

int aitvl_cuda_encode_twosided_ctx(
        AitvlEncCtx * ctx,
        ggml_type type,
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * col_plan,
        const ai4_v3_row_hess_plan * row_plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms) {
    if (!aitvl_enc_ctx_enabled()) {
        AitvlEncCache legacy_cache;
        legacy_cache.legacy_mode = true;
        cudaGetDevice(&legacy_cache.dev);
        return aitvl_cuda_encode_twosided_impl(legacy_cache, type, W_host, M, K, col_plan, row_plan, pis_host, opts, dst_host, dst_nbytes, elapsed_ms);
    }
    AitvlEncCtx * use = ctx ? ctx : aitvl_get_tls_ctx();
    if (!use) {
        AitvlEncCache legacy_cache;
        legacy_cache.legacy_mode = true;
        cudaGetDevice(&legacy_cache.dev);
        return aitvl_cuda_encode_twosided_impl(legacy_cache, type, W_host, M, K, col_plan, row_plan, pis_host, opts, dst_host, dst_nbytes, elapsed_ms);
    }
    return aitvl_cuda_encode_twosided_impl(use->cache, type, W_host, M, K, col_plan, row_plan, pis_host, opts, dst_host, dst_nbytes, elapsed_ms);
}

int aitvl_cuda_encode_twosided(
        ggml_type type,
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * col_plan,
        const ai4_v3_row_hess_plan * row_plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms) {
    return aitvl_cuda_encode_twosided_ctx(nullptr, type, W_host, M, K, col_plan, row_plan, pis_host, opts, dst_host, dst_nbytes, elapsed_ms);
}

// =================================================================================================
// S7: Batched Multi-Expert CUDA Encoder (B=32 default for AIT2V..AIT35V2, kill switch AMP_ENC_BATCH=1)
// =================================================================================================

static void aitvl_batch_free_transient(AitvlEncCache & c, cudaStream_t stream, bool legacy_sync) {
    (void) aitvl_sync_stream(stream, legacy_sync, &c.stats);
    std::lock_guard<std::mutex> lk(g_vram_alloc_mu);
    c.free_transient_slots();
    c.free_slot(c.s_b_Q);
    c.free_slot(c.s_b_E);
    c.free_slot(c.s_b_blk_X);
    c.free_slot(c.s_b_blk_dst);
}

static int aitvl_cuda_encode_batch_run_sub(
        AitvlEncCache & c,
        int cur_dev,
        ggml_type type,
        int fmt_id,
        int64_t M, int64_t K,
        size_t sb,
        int B_blk, int n_blk_h, int n_seg,
        bool has_row_plan, int64_t eff_br, int64_t row_plan_br,
        bool has_pis,
        const std::vector<int> & idxs,
        AitvlBatchExpert * experts,
        const std::vector<std::shared_ptr<const CachedColPlan>> & col_entries,
        const std::vector<std::shared_ptr<const CachedRowPlan>> & row_entries,
        AitvlBatchStats * stats_out) {
    const int b_cur = (int) idxs.size();
    if (b_cur <= 0) return 0;

    const cudaStream_t stream = c.stream;
    const bool legacy_sync = c.legacy_mode;
    const size_t mat_floats = (size_t) M * (size_t) K;
    const size_t mat_bytes  = mat_floats * sizeof(float);
    const size_t mat_dst_b  = (size_t) (M / AITVL_SLAB_ROWS) * sb;
    const size_t h_exp_floats = (size_t) n_blk_h * (size_t) B_blk * (size_t) B_blk;
    const size_t u_exp_floats = (size_t) K * (size_t) K;
    const size_t ub_exp_floats = h_exp_floats;
    const size_t db_exp_floats = (size_t) n_blk_h * (size_t) B_blk;
    const size_t uo_exp_floats = (size_t) M * (size_t) M;

    const bool all_same_col = [&]() {
        const CachedColPlan * p0 = col_entries[0].get();
        for (int e = 1; e < b_cur; ++e) if (col_entries[e].get() != p0) return false;
        return true;
    }();
    const bool all_same_row = has_row_plan && [&]() {
        const CachedRowPlan * p0 = row_entries[0].get();
        for (int e = 1; e < b_cur; ++e) if (row_entries[e].get() != p0) return false;
        return true;
    }();
    const bool all_same_pis = has_pis && [&]() {
        const float * p0 = experts[idxs[0]].pis_host;
        for (int e = 1; e < b_cur; ++e) {
            if (experts[idxs[e]].pis_host == p0) continue;
            if (std::memcmp(experts[idxs[e]].pis_host, p0, (size_t) K * sizeof(float)) != 0) return false;
        }
        return true;
    }();

    const bool has_cw     = col_entries[0]->has_cw;
    const bool has_h_ldlq = col_entries[0]->has_h_ldlq;
    const bool has_full_U = has_h_ldlq && col_entries[0]->has_full_U;
    const bool has_u_blk  = (col_entries[0]->d_U_blk != nullptr && col_entries[0]->d_D_blk != nullptr);

    AitvlBatchView bv{};
    bv.B_cur      = b_cur;
    bv.exp_rows   = has_row_plan ? (int) eff_br : (int) M;
    bv.has_cw     = has_cw;
    bv.has_h_ldlq = has_h_ldlq;
    bv.has_full_U = has_full_U;
    bv.stats      = stats_out;

    if (stats_out) {
        stats_out->B_blk           = B_blk;
        stats_out->n_blk_h         = n_blk_h;
        stats_out->has_full_U      = has_full_U;
        stats_out->has_h_ldlq      = has_h_ldlq;
        stats_out->shared_col_plan = all_same_col;
        stats_out->shared_row_plan = all_same_row;
        stats_out->has_row_plan    = has_row_plan;
    }

    // Allocate batch device buffers through S6's g_vram_alloc_mu + halve-and-retry path.
    const size_t round_rows = has_row_plan ? (size_t) eff_br : (size_t) M;
    const size_t round_mat_b = round_rows * (size_t) K * sizeof(float);
    const size_t round_dst_b = (round_rows / AITVL_SLAB_ROWS) * sb;
    const bool alloc_ok =
        c.ensure_slot(c.s_b_W,   (size_t) b_cur * mat_bytes,   true, true) &&
        c.ensure_slot(c.s_b_dst, (size_t) b_cur * mat_dst_b,   true, true) &&
        (!has_row_plan || (
            c.ensure_slot(c.s_b_X,       (size_t) b_cur * mat_bytes,   true, true) &&
            c.ensure_slot(c.s_b_blk_X,   (size_t) b_cur * round_mat_b, true, true) &&
            c.ensure_slot(c.s_b_blk_dst, (size_t) b_cur * round_dst_b, true, true) &&
            c.ensure_slot(c.s_b_Q,       (size_t) b_cur * round_mat_b, true, true) &&
            c.ensure_slot(c.s_b_E,       (size_t) b_cur * round_mat_b, true, true))) &&
        (!has_pis || c.ensure_slot(c.s_b_pis, (all_same_pis ? 1u : (size_t) b_cur) * (size_t) K * sizeof(float), true, true)) &&
        (all_same_col || (
            (!has_cw     || c.ensure_slot(c.s_b_cw,   (size_t) b_cur * (size_t) K * sizeof(float), true, true)) &&
            (!has_h_ldlq || c.ensure_slot(c.s_b_H,    (size_t) b_cur * h_exp_floats * sizeof(float), true, true)) &&
            (!has_full_U || c.ensure_slot(c.s_b_U,    (size_t) b_cur * u_exp_floats * sizeof(float), true, true)) &&
            (!has_u_blk  || (c.ensure_slot(c.s_b_Ublk, (size_t) b_cur * ub_exp_floats * sizeof(float), true, true) &&
                             c.ensure_slot(c.s_b_Dblk, (size_t) b_cur * db_exp_floats * sizeof(float), true, true))))) &&
        (!has_row_plan || all_same_row || c.ensure_slot(c.s_b_Uo, (size_t) b_cur * uo_exp_floats * sizeof(float), true, true));

    if (!alloc_ok) return -10;

    float   * d_W_all   = reinterpret_cast<float *>(c.s_b_W.ptr);
    uint8_t * d_dst_all = reinterpret_cast<uint8_t *>(c.s_b_dst.ptr);
    float   * d_X_all   = has_row_plan ? reinterpret_cast<float *>(c.s_b_X.ptr) : d_W_all;
    float   * d_blk_X   = has_row_plan ? reinterpret_cast<float *>(c.s_b_blk_X.ptr) : d_W_all;
    uint8_t * d_blk_dst = has_row_plan ? reinterpret_cast<uint8_t *>(c.s_b_blk_dst.ptr) : d_dst_all;
    float   * d_Q_blk   = has_row_plan ? reinterpret_cast<float *>(c.s_b_Q.ptr) : nullptr;
    float   * d_E_blk   = has_row_plan ? reinterpret_cast<float *>(c.s_b_E.ptr) : nullptr;
    float   * d_pis     = has_pis ? reinterpret_cast<float *>(c.s_b_pis.ptr) : nullptr;

    int rc = 0;
    auto cu_ok = [&](cudaError_t e) { if (e != cudaSuccess) { rc = -10; return false; } return true; };

    if (all_same_col) {
        bv.cw_stride = 0u; bv.h_stride = 0u; bv.ub_stride = 0u; bv.db_stride = 0u; bv.u_stride = 0u;
        bv.d_cw    = col_entries[0]->d_cw;
        bv.d_H_all = col_entries[0]->d_H_all;
        bv.d_U_blk = col_entries[0]->d_U_blk;
        bv.d_D_blk = col_entries[0]->d_D_blk;
        bv.d_U     = col_entries[0]->d_U;
    } else {
        bv.cw_stride = has_cw     ? (size_t) K      : 0u;
        bv.h_stride  = has_h_ldlq ? h_exp_floats    : 0u;
        bv.ub_stride = has_u_blk  ? ub_exp_floats   : 0u;
        bv.db_stride = has_u_blk  ? db_exp_floats   : 0u;
        bv.u_stride  = has_full_U ? u_exp_floats    : 0u;
        float * p_cw = has_cw     ? reinterpret_cast<float *>(c.s_b_cw.ptr)   : nullptr;
        float * p_H  = has_h_ldlq ? reinterpret_cast<float *>(c.s_b_H.ptr)    : nullptr;
        float * p_Ub = has_u_blk  ? reinterpret_cast<float *>(c.s_b_Ublk.ptr) : nullptr;
        float * p_Db = has_u_blk  ? reinterpret_cast<float *>(c.s_b_Dblk.ptr) : nullptr;
        float * p_U  = has_full_U ? reinterpret_cast<float *>(c.s_b_U.ptr)    : nullptr;
        for (int e = 0; e < b_cur && rc == 0; ++e) {
            if (p_cw) cu_ok(cudaMemcpyAsync(p_cw + (size_t) e * bv.cw_stride, col_entries[e]->d_cw, (size_t) K * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            if (p_H)  cu_ok(cudaMemcpyAsync(p_H  + (size_t) e * bv.h_stride,  col_entries[e]->d_H_all, h_exp_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            if (p_Ub) cu_ok(cudaMemcpyAsync(p_Ub + (size_t) e * bv.ub_stride, col_entries[e]->d_U_blk, ub_exp_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            if (p_Db) cu_ok(cudaMemcpyAsync(p_Db + (size_t) e * bv.db_stride, col_entries[e]->d_D_blk, db_exp_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            if (p_U)  cu_ok(cudaMemcpyAsync(p_U  + (size_t) e * bv.u_stride,  col_entries[e]->d_U, u_exp_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
        if (rc != 0) return rc;
        bv.d_cw = p_cw; bv.d_H_all = p_H; bv.d_U_blk = p_Ub; bv.d_D_blk = p_Db; bv.d_U = p_U;
    }

    const float * d_Uo = nullptr;
    size_t uo_e_stride = 0u;
    if (has_row_plan) {
        if (all_same_row) {
            d_Uo = row_entries[0]->d_Uo;
            uo_e_stride = 0u;
        } else {
            float * p_Uo = reinterpret_cast<float *>(c.s_b_Uo.ptr);
            for (int e = 0; e < b_cur && rc == 0; ++e) {
                cu_ok(cudaMemcpyAsync(p_Uo + (size_t) e * uo_exp_floats, row_entries[e]->d_Uo, uo_exp_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            }
            if (rc != 0) return rc;
            d_Uo = p_Uo;
            uo_e_stride = uo_exp_floats;
        }
    }

    // Timing event around GPU work + H2D/D2H for the batch.
    const bool want_timing = (stats_out != nullptr);
    if (want_timing) {
        if (!c.ev0) {
            if (!cu_ok(cudaEventCreate(&c.ev0)) || !cu_ok(cudaEventCreate(&c.ev1))) return rc;
        }
        cu_ok(cudaEventRecord(c.ev0, stream));
        if (rc != 0) return rc;
    }

    for (int e = 0; e < b_cur && rc == 0; ++e) {
        cu_ok(cudaMemcpyAsync(d_W_all + (size_t) e * mat_floats, experts[idxs[e]].W_host, mat_bytes, cudaMemcpyHostToDevice, stream));
    }
    if (rc == 0) cu_ok(cudaMemsetAsync(d_dst_all, 0, (size_t) b_cur * mat_dst_b, stream));
    if (rc == 0 && has_pis) {
        if (all_same_pis) {
            cu_ok(cudaMemcpyAsync(d_pis, experts[idxs[0]].pis_host, (size_t) K * sizeof(float), cudaMemcpyHostToDevice, stream));
        } else {
            for (int e = 0; e < b_cur && rc == 0; ++e) {
                cu_ok(cudaMemcpyAsync(d_pis + (size_t) e * (size_t) K, experts[idxs[e]].pis_host, (size_t) K * sizeof(float), cudaMemcpyHostToDevice, stream));
            }
        }
        if (rc == 0) {
            const dim3 pg((unsigned) ((K + 255) / 256), (unsigned) std::min<int64_t>(M, 1024), (unsigned) b_cur);
            k_aitvl_inv_scale_cols_batch<<<pg, 256, 0, stream>>>(d_W_all, d_pis, M, K, mat_floats, all_same_pis ? 0u : (size_t) K);
            cu_ok(cudaGetLastError());
        }
    }
    if (rc != 0) return rc;

    const ai4_v3_encode_opts & base_opts = experts[idxs[0]].opts;
    if (!has_row_plan) {
        bv.exp_rows = (int) M;
        rc = aitvl_cuda_encode_tensor_ex_impl(
                type, nullptr, (int64_t) b_cur * M, K, nullptr, nullptr, base_opts,
                nullptr, (size_t) b_cur * mat_dst_b, nullptr, c, nullptr,
                d_W_all, d_dst_all, &bv);
    } else {
        cu_ok(cudaMemcpyAsync(d_X_all, d_W_all, (size_t) b_cur * mat_bytes, cudaMemcpyDeviceToDevice, stream));
        for (int64_t r0 = 0; r0 < M && rc == 0; ) {
            int64_t nr = std::min<int64_t>(eff_br, M - r0);
            if (row_plan_br >= AITVL_SLAB_ROWS) {
                const int64_t to_blk_end = row_plan_br - (r0 % row_plan_br);
                nr = std::min<int64_t>(nr, std::max<int64_t>(AITVL_SLAB_ROWS, to_blk_end));
            }
            const int64_t r_next = r0 + nr;
            const size_t blk_elems = (size_t) b_cur * (size_t) nr * (size_t) K;
            const size_t rnd_dst_b = (size_t) (nr / AITVL_SLAB_ROWS) * sb;
            const size_t r0_dst_off = (size_t) (r0 / AITVL_SLAB_ROWS) * sb;

            k_aitvl_gather_rows<<<(unsigned) ((blk_elems + 255u) / 256u), 256, 0, stream>>>(d_X_all, d_blk_X, b_cur, M, K, r0, nr);
            if (!cu_ok(cudaGetLastError())) break;

            bv.exp_rows = (int) nr;
            rc = aitvl_cuda_encode_tensor_ex_impl(
                    type, nullptr, (int64_t) b_cur * nr, K, nullptr, nullptr, base_opts,
                    nullptr, (size_t) b_cur * rnd_dst_b, nullptr, c, nullptr,
                    d_blk_X, d_blk_dst, &bv);
            if (rc != 0) break;

            const size_t tot_dst_b = (size_t) b_cur * rnd_dst_b;
            k_aitvl_scatter_slabs<<<(unsigned) ((tot_dst_b + 255u) / 256u), 256, 0, stream>>>(d_blk_dst, d_dst_all, b_cur, rnd_dst_b, mat_dst_b, r0_dst_off);
            if (!cu_ok(cudaGetLastError())) break;
            if (r_next >= M) break;

            if (!aitvl_launch_dequant_slabs(fmt_id, d_blk_dst, d_Q_blk, (int) ((int64_t) b_cur * nr), (int) K, n_seg, stream)) {
                rc = 12; break;
            }
            k_aitvl_sub_err_batch<<<(unsigned) ((blk_elems + 255u) / 256u), 256, 0, stream>>>(d_W_all, d_Q_blk, d_E_blk, b_cur, M, K, r0, nr);
            if (!cu_ok(cudaGetLastError())) break;

            const int64_t rem = M - r_next;
            const unsigned gy = (unsigned) std::min<int64_t>(rem, (b_cur > 1) ? 32 : 1024);
            const dim3 grid((unsigned) ((K + 255) / 256), gy, (unsigned) b_cur);
            if (stats_out) {
                stats_out->row_fb_grid_x = (int) grid.x;
                stats_out->row_fb_grid_y = (int) grid.y;
                stats_out->row_fb_grid_z = (int) grid.z;
            }
            const size_t e_e_stride = (size_t) nr * (size_t) K;
            if (nr == AITVL_SLAB_ROWS) {
                k_aitvl_row_feedback_batch_t<AITVL_SLAB_ROWS><<<grid, 256, 0, stream>>>(
                        d_X_all + (size_t) r_next * (size_t) K,
                        d_Uo + (size_t) r0 * (size_t) M + (size_t) r_next,
                        d_E_blk, M, K, nr, rem, mat_floats, uo_e_stride, e_e_stride);
            } else {
                k_aitvl_row_feedback_batch_t<0><<<grid, 256, 0, stream>>>(
                        d_X_all + (size_t) r_next * (size_t) K,
                        d_Uo + (size_t) r0 * (size_t) M + (size_t) r_next,
                        d_E_blk, M, K, nr, rem, mat_floats, uo_e_stride, e_e_stride);
            }
            if (!cu_ok(cudaGetLastError())) break;
            r0 += nr;
        }
    }

    if (rc == 0) {
        for (int e = 0; e < b_cur && rc == 0; ++e) {
            cu_ok(cudaMemcpyAsync(experts[idxs[e]].dst_host, d_dst_all + (size_t) e * mat_dst_b, mat_dst_b, cudaMemcpyDeviceToHost, stream));
        }
    }

    if (want_timing && c.ev0 && c.ev1) {
        cudaError_t er = cudaEventRecord(c.ev1, stream);
        cudaError_t es = (er == cudaSuccess) ? cudaEventSynchronize(c.ev1) : er;
        c.stats.sync_count++;
        if (es != cudaSuccess) {
            (void) cudaGetLastError();
            if (rc == 0) rc = -10;
        } else {
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, c.ev0, c.ev1);
            stats_out->gpu_ms += ms;
        }
    } else {
        if (!aitvl_sync_stream(stream, legacy_sync, &c.stats) && rc == 0) rc = -10;
    }
    return rc;
}

int aitvl_cuda_encode_batch(
        AitvlEncCtx * ctx,
        int B,
        ggml_type type,
        int64_t M, int64_t K,
        AitvlBatchExpert * experts,
        int n_experts,
        AitvlBatchStats * stats_out) {
    if (stats_out) *stats_out = AitvlBatchStats{};
    const size_t sb = ggml_aitvl_slab_nbytes(type, K);
    if (!experts || n_experts <= 0 || sb == 0 || M <= 0 || (M % AITVL_SLAB_ROWS) != 0) return 1;
    const int fmt_id = (type == GGML_TYPE_AIT175V) ? 0
                     : (type == GGML_TYPE_AIT2V)   ? 1
                     : (type == GGML_TYPE_AIT25V)  ? 2
                     : (type == GGML_TYPE_AIT3V)   ? 3
                     : (type == GGML_TYPE_AIT35V)  ? 4
                     : (type == GGML_TYPE_AIT3V2)  ? 5
                     : (type == GGML_TYPE_AIT35V2) ? 6
                     : (type == GGML_TYPE_AIT25V2) ? 7 : -1;
    if (fmt_id < 0) return -1;

    const int eff_b = aitvl_enc_batch_size(type, (B > 0) ? B : AITVL_BATCH_DEFAULT_B);
    if (stats_out) stats_out->effective_B = eff_b;

    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) return -10;

    AitvlEncCtx local_ctx;
    local_ctx.cache.legacy_mode = true;
    local_ctx.cache.dev = cur_dev;
    AitvlEncCtx * use = nullptr;
    if (!aitvl_enc_ctx_enabled()) {
        use = &local_ctx;
    } else {
        use = ctx ? ctx : aitvl_get_tls_ctx();
        if (!use) use = &local_ctx;
    }
    AitvlEncCache & c = use->cache;
    if (!c.legacy_mode && cur_dev != c.dev) return -30;

    const size_t expected_dst_b = (size_t) (M / AITVL_SLAB_ROWS) * sb;
    int anchor_idx = -1;
    for (int i = 0; i < n_experts; ++i) {
        experts[i].rc = 0;
        experts[i].needs_retry = false;
        if (!experts[i].W_host || !experts[i].dst_host || experts[i].dst_nbytes != expected_dst_b) {
            experts[i].rc = 1;
            experts[i].needs_retry = true;
            if (stats_out) stats_out->num_retries++;
            continue;
        }
        if (experts[i].row_plan && !experts[i].row_plan->U_O.empty() && experts[i].row_plan->M == M &&
            experts[i].row_plan->U_O.size() < (size_t) M * (size_t) M) {
            experts[i].rc = 3;
            experts[i].needs_retry = true;
            if (stats_out) stats_out->num_retries++;
            continue;
        }
        if (experts[i].opts.sink_cap > 0.0f && !ai4_v3_format_supports_sink(type)) {
            experts[i].rc = -2;
            experts[i].needs_retry = true;
            if (stats_out) stats_out->num_retries++;
            continue;
        }
        if (anchor_idx < 0) anchor_idx = i;
    }
    if (anchor_idx < 0) return 1;

    std::vector<int> group;
    group.reserve((size_t) n_experts);
    for (int i = anchor_idx; i < n_experts; ++i) {
        if (experts[i].needs_retry) continue;
        if (i != anchor_idx && !aitvl_batch_can_group(experts[anchor_idx], experts[i], type, M, K)) {
            experts[i].rc = -31;
            experts[i].needs_retry = true;
            if (stats_out) stats_out->num_retries++;
            continue;
        }
        group.push_back(i);
    }

    const AitvlBatchExpert & anchor = experts[anchor_idx];
    const bool allow_href = (std::getenv("AMP_AITVL_NO_HREFINE") == nullptr || std::atoi(std::getenv("AMP_AITVL_NO_HREFINE")) == 0);
    const bool want_ait2v_intra_ldlq = (type == GGML_TYPE_AIT2V && aitvl_shifted_beam_enabled() && aitvl_intra_ldlq_enabled());
    const int B_blk = (type == GGML_TYPE_AIT175V || type == GGML_TYPE_AIT2V) ? 256 : ggml_aitvl_ring_k(K);
    const int n_blk_h = (int) (K / B_blk);
    const int n_seg = (type == GGML_TYPE_AIT25V) ? ggml_ait25v_n_seg(K) : 1;
    const int64_t eff_br = aitvl_batch_effective_br(anchor.row_plan, M);
    const bool has_row_plan = (eff_br > 0);
    const int64_t row_plan_br = has_row_plan ? anchor.row_plan->br : 0;
    const bool has_pis = (anchor.pis_host != nullptr);

    AitvlActiveLaneGuard batch_lane_guard(cur_dev);
    const size_t est_col_plan_b = (anchor.col_plan ? (size_t) K * sizeof(float) : 0u)
        + ((allow_href && anchor.opts.use_ldlq && anchor.col_plan) ? (size_t) n_blk_h * (size_t) B_blk * (size_t) B_blk * sizeof(float) : 0u)
        + ((allow_href && anchor.opts.use_ldlq && anchor.col_plan && !anchor.col_plan->is_diag_only && (int64_t) anchor.col_plan->U_rot.size() == K * K && n_blk_h > 1)
           ? (size_t) K * (size_t) K * sizeof(float) : 0u);
    const size_t est_row_plan_b = has_row_plan ? ((size_t) M * (size_t) M * sizeof(float)) : 0u;

    int first_err = 0;
    int chunk_b = eff_b;
    size_t pos = 0;
    while (pos < group.size()) {
        const int take = (int) std::min<size_t>((size_t) chunk_b, group.size() - pos);
        std::vector<int> sub_idxs(group.begin() + (std::ptrdiff_t) pos, group.begin() + (std::ptrdiff_t) (pos + (size_t) take));
        std::vector<std::shared_ptr<const CachedColPlan>> col_entries;
        std::vector<std::shared_ptr<const CachedRowPlan>> row_entries;
        col_entries.reserve((size_t) take);
        if (has_row_plan) row_entries.reserve((size_t) take);

        bool oom_halve = false;
        std::vector<int> ready_idxs;
        ready_idxs.reserve((size_t) take);
        for (int e = 0; e < take; ++e) {
            AitvlBatchExpert & ex = experts[sub_idxs[e]];
            std::shared_ptr<CachedColPlan> ctmp;
            int crc = 0;
            if (!c.legacy_mode) {
                const AitvlColPlanKey ckey = aitvl_make_col_plan_key(cur_dev, K, B_blk, n_blk_h, ex.col_plan, allow_href, ex.opts.use_ldlq, want_ait2v_intra_ldlq);
                bool hit = false;
                crc = aitvl_plan_get_or_build(g_col_plan_cache, cur_dev, ckey, est_col_plan_b, hit, ctmp, [&](std::shared_ptr<CachedColPlan> & built) {
                    return aitvl_build_cached_col_plan(cur_dev, c.stream, c.legacy_mode, type, K, B_blk, n_blk_h, ex.col_plan, allow_href, ex.opts.use_ldlq, want_ait2v_intra_ldlq, built);
                });
                if (crc == 0) { if (hit) c.stats.plan_cache_hits++; else c.stats.plan_cache_misses++; }
            } else {
                crc = aitvl_build_cached_col_plan(cur_dev, c.stream, c.legacy_mode, type, K, B_blk, n_blk_h, ex.col_plan, allow_href, ex.opts.use_ldlq, want_ait2v_intra_ldlq, ctmp);
            }
            if (crc != 0) {
                if ((crc == -10 || crc == -20) && take > 1) {
                    chunk_b = std::max(1, take / 2);
                    oom_halve = true;
                    break;
                }
                ex.rc = crc;
                ex.needs_retry = true;
                if (stats_out) stats_out->num_retries++;
                if (first_err == 0) first_err = crc;
                continue;
            }

            std::shared_ptr<CachedRowPlan> rtmp;
            if (has_row_plan) {
                int rrc = 0;
                if (!c.legacy_mode) {
                    const AitvlRowPlanKey rkey = aitvl_make_row_plan_key(cur_dev, M, ex.row_plan);
                    bool hit = false;
                    rrc = aitvl_plan_get_or_build(g_row_plan_cache, cur_dev, rkey, est_row_plan_b, hit, rtmp, [&](std::shared_ptr<CachedRowPlan> & built) {
                        return aitvl_build_cached_row_plan(cur_dev, c.stream, c.legacy_mode, M, ex.row_plan, built);
                    });
                    if (rrc == 0) { if (hit) c.stats.uo_cache_hits++; else c.stats.uo_cache_misses++; }
                } else {
                    rrc = aitvl_build_cached_row_plan(cur_dev, c.stream, c.legacy_mode, M, ex.row_plan, rtmp);
                }
                if (rrc != 0) {
                    if ((rrc == -10 || rrc == -20) && take > 1) {
                        chunk_b = std::max(1, take / 2);
                        oom_halve = true;
                        break;
                    }
                    ex.rc = rrc;
                    ex.needs_retry = true;
                    if (stats_out) stats_out->num_retries++;
                    if (first_err == 0) first_err = rrc;
                    continue;
                }
                row_entries.push_back(std::move(rtmp));
            }
            col_entries.push_back(std::move(ctmp));
            ready_idxs.push_back(sub_idxs[e]);
        }
        if (oom_halve) {
            aitvl_batch_free_transient(c, c.stream, c.legacy_mode);
            continue;
        }
        if (ready_idxs.empty()) {
            pos += (size_t) take;
            continue;
        }

        // Verify resolved column-plan capabilities match within this batch; split out any mismatch cleanly.
        std::vector<int> kept_idxs;
        std::vector<std::shared_ptr<const CachedColPlan>> kept_col;
        std::vector<std::shared_ptr<const CachedRowPlan>> kept_row;
        const CachedColPlan * c0 = col_entries[0].get();
        for (size_t e = 0; e < ready_idxs.size(); ++e) {
            const CachedColPlan * ce = col_entries[e].get();
            const bool match = (ce->has_cw == c0->has_cw) &&
                               (ce->has_h_ldlq == c0->has_h_ldlq) &&
                               (ce->has_full_U == c0->has_full_U) &&
                               ((ce->d_U_blk != nullptr && ce->d_D_blk != nullptr) == (c0->d_U_blk != nullptr && c0->d_D_blk != nullptr));
            if (!match) {
                experts[ready_idxs[e]].rc = -31;
                experts[ready_idxs[e]].needs_retry = true;
                if (stats_out) stats_out->num_retries++;
                continue;
            }
            kept_idxs.push_back(ready_idxs[e]);
            kept_col.push_back(std::move(col_entries[e]));
            if (has_row_plan) kept_row.push_back(std::move(row_entries[e]));
        }

        if (kept_idxs.empty()) {
            pos += (size_t) take;
            continue;
        }
        const int brc = aitvl_cuda_encode_batch_run_sub(
                c, cur_dev, type, fmt_id, M, K, sb, B_blk, n_blk_h, n_seg,
                has_row_plan, eff_br, row_plan_br, has_pis,
                kept_idxs, experts, kept_col, kept_row, stats_out);
        if ((brc == -10 || brc == -20) && (int) kept_idxs.size() > 1) {
            (void) cudaGetLastError();
            aitvl_batch_free_transient(c, c.stream, c.legacy_mode);
            chunk_b = std::max(1, (int) kept_idxs.size() / 2);
            continue;
        }
        if (brc != 0) {
            for (int orig_i : kept_idxs) {
                experts[orig_i].rc = brc;
                experts[orig_i].needs_retry = true;
                if (stats_out) stats_out->num_retries++;
            }
            if (first_err == 0) first_err = brc;
        } else if (stats_out) {
            stats_out->num_batches++;
        }
        pos += (size_t) take;
        chunk_b = eff_b;
    }
    return first_err;
}
