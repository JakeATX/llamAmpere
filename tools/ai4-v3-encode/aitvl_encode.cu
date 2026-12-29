// =================================================================================================
// Ampere CUDA Encoders for Next-Gen Vernier Low-Bit Formats:
//   - AIT2V  (134): backward-stepping linear beam Viterbi (M=256/512, T=4/8, 0-pad K%256==0)
//   - AIT25V (135): 2-pass exact midpoint-locked Viterbi (L=16, FP16 SMEM cost, R=512 & R=256)
//   - AIT3V  (136): 2-pass midpoint-rolled beam Viterbi (R=512 & R=256)
//   - AIT35V (137): 2-pass exact midpoint-locked Viterbi (IH4_4b, L=18, FP16 SMEM cost, R=512 & R=256)
// All 4 consume col_w (from col_plan->S_ch), opts.row_w, pis, and row_plan->U_O two-sided feedback!
// Zero competitor names.
// =================================================================================================

#include "aitvl_encode.h"
#include "../../ggml/src/ggml-ai4.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

// -------------------------------------------------------------------------------------------------
// 1. AIT2V GPU Backward-Stepping Linear Beam Encoder (per-row, exact K/4 steps, col_w curvature!)
// -------------------------------------------------------------------------------------------------
template <int M_BEAM, int T_PER_P, int ITERS_THR>
__global__ void k_ait2v_enc_beam(
        const float * __restrict__ x_rot,   // [M, K]
        const float * __restrict__ col_w,   // [K] (nullable)
        const float * __restrict__ d_in,    // [M]
        uint8_t     * __restrict__ w_out,   // packed GGUF slabs
        int M, int K,
        uint16_t    * __restrict__ bp_par,  // [M, n_steps, M_BEAM]
        uint8_t     * __restrict__ bp_b) {  // [M, n_steps, M_BEAM]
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
            float best_c[T_PER_P]; uint32_t best_st[T_PER_P]; uint8_t best_by[T_PER_P];
            #pragma unroll
            for (int k = 0; k < T_PER_P; ++k) { best_c[k] = 1e30f; best_st[k] = 0u; best_by[k] = 0u; }
            for (uint32_t b = 0; b < 256; ++b) {
                const uint32_t nst = ps_sh | b;
                const uint32_t q   = dev_ait2v_q4(nst);
                const float d0 = t0 - ((float) ( q        & 0xFFu) - AIT2V_CENTRE);
                const float d1 = t1 - ((float) ((q >>  8) & 0xFFu) - AIT2V_CENTRE);
                const float d2 = t2 - ((float) ((q >> 16) & 0xFFu) - AIT2V_CENTRE);
                const float d3 = t3 - ((float) ((q >> 24) & 0xFFu) - AIT2V_CENTRE);
                const float c  = fmaf(w3 * d3, d3, fmaf(w2 * d2, d2, fmaf(w1 * d1, d1, fmaf(w0 * d0, d0, pc))));
                if (c < best_c[T_PER_P - 1]) {
                    int pos = T_PER_P - 1;
                    while (pos > 0 && c < best_c[pos - 1]) {
                        best_c[pos] = best_c[pos - 1]; best_st[pos] = best_st[pos - 1]; best_by[pos] = best_by[pos - 1]; --pos;
                    }
                    best_c[pos] = c; best_st[pos] = nst; best_by[pos] = (uint8_t) b;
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
        int M, int K, int n_seg) {
    constexpr int L      = AIT25V_L_BITS;       // 16
    constexpr int S      = 1 << (L - 5);        // 2048
    constexpr int STEPS  = RING_K / 2;          // 256 or 128
    constexpr int WORDS  = (RING_K == 512) ? 40 : 20;
    constexpr int MASK_L = AIT25V_MASK;
    constexpr int SHIFT_TOP = L - 10;           // 6
    constexpr int LOCK_N = (L + 4) / 5;         // 4

    const int n_blk = K / RING_K;
    const int ring  = blockIdx.x;
    if (ring >= M * n_blk) return;
    const int row = ring / n_blk, blk = ring % n_blk;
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
    const float * cw  = col_w ? (col_w + (size_t) blk * RING_K) : nullptr;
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
        int M, int K, int n_seg) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * n_seg) return;
    const int row = idx / n_seg, seg = idx % n_seg;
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
        int M, int K) {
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
    const int ring  = blockIdx.x;
    if (ring >= M * n_blk) return;
    const int row = ring / n_blk, blk = ring % n_blk;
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
    const float * cw = col_w ? (col_w + (size_t) blk * RING_K) : nullptr;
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
        int M, int K) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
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
        int M, int K) {
    constexpr int L = AIT35V_L_BITS, O = L - 7, S = 1 << O; // L=18, O=11, S=2048
    constexpr int STEPS = RING_K / 2, MID = STEPS / 2;
    constexpr int ROW_WORDS = (RING_K == 512) ? 56 : 28;
    constexpr int ROW_BYTES = ROW_WORDS * 4;
    constexpr int BLK_B     = 16 * ROW_BYTES;
    const int n_blk = K / RING_K;
    const int b = blockIdx.x;
    if (b >= M * n_blk) return;
    const int row = b / n_blk, blk = b % n_blk;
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
    const float * cw = col_w ? (col_w + (size_t) blk * RING_K) : nullptr;
    const float inv_u = 1.0f / unit, u2 = unit * unit;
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
        if (tid == 0) {
            float m = __half2float(s_h[buf][0]);
            for (int s = 1; s < S; ++s) { const float v = __half2float(s_h[buf][s]); if (v < m) m = v; }
            s_minv = m;
        }
        __syncthreads();
        for (int s = tid; s < S; s += 256) s_h[buf][s] = __float2half(__half2float(s_h[buf][s]) - s_minv);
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
                best = fminf(best, fmaf((w0 * d0 * d0 + w1 * d1 * d1), u2, pm));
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
                const float m  = fmaf((w0 * d0 * d0 + w1 * d1 * d1), u2, pm);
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
        int M, int K) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M) return;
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

static __global__ void k_aitvl_row_feedback(float * X, const float * U, const float * E, int64_t M, int64_t K, int64_t nr, int64_t remaining) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= K) return;
    for (int64_t r = blockIdx.y; r < remaining; r += gridDim.y) {
        float x = X[r * K + c];
        for (int64_t i = 0; i < nr; ++i) x = fmaf(U[i * M + r], E[i * K + c], x);
        X[r * K + c] = x;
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

static __global__ void __launch_bounds__(256) k_ait175v_enc_lin(
        const float * __restrict__ X,
        const float * __restrict__ col_w,
        const float * __restrict__ d_in,
        uint8_t * __restrict__ W_base,
        uint8_t * __restrict__ bp_buf,
        float * __restrict__ dp_buf,
        int M, int K, int row_off) {
    constexpr int L = AIT175V_L_BITS;
    constexpr int S = 1 << (L - 3); // 131,072
    constexpr uint32_t MASK = AIT175V_MASK;
    constexpr int NT = 256;

    const int lr  = blockIdx.x;
    const int row = row_off + lr;
    if (row >= M) return;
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

int aitvl_cuda_encode_tensor_ex(
        ggml_type type,
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms) {
    const size_t sb = ggml_aitvl_slab_nbytes(type, K);
    if (!W_host || !dst_host || sb == 0 || M <= 0 || (M % AITVL_SLAB_ROWS) != 0) return 1;
    if (dst_nbytes != (size_t) (M / AITVL_SLAB_ROWS) * sb) return 2;

    std::vector<float> col_w;
    const bool has_cw = aitvl_extract_col_weights(plan, K, col_w);
    const float * cw_h = has_cw ? col_w.data() : nullptr;

    // Rotate input matrix on host (fast OpenMP-friendly FWHT256).
    std::vector<float> x_rot((size_t) M * (size_t) K);
    for (int64_t r = 0; r < M; ++r) {
        const float * wr = W_host + (size_t) r * (size_t) K;
        float * xr = x_rot.data() + (size_t) r * (size_t) K;
        float tmp[256];
        for (int64_t b = 0; b < K / 256; ++b) {
            for (int i = 0; i < 256; ++i) {
                const int64_t c = b * 256 + i;
                tmp[i] = pis_host ? wr[c] * ((pis_host[c] != 0.0f) ? (1.0f / pis_host[c]) : 1.0f) : wr[c];
            }
            aitvl_enc_rot256_h(tmp, xr + b * 256);
        }
    }

    // Build initial scales (per-row for AIT2V/AIT3V/AIT35V, per-2048-segment for AIT25V).
    const int n_seg = (type == GGML_TYPE_AIT25V) ? ggml_ait25v_n_seg(K) : 1;
    std::vector<float> d_init((size_t) M * (size_t) n_seg, 0.0f);
    const float def_unit = (type == GGML_TYPE_AIT2V)  ? AIT2V_DEFAULT_UNIT
                         : (type == GGML_TYPE_AIT25V) ? AIT25V_DEFAULT_UNIT
                         : (type == GGML_TYPE_AIT3V)  ? AIT3V_DEFAULT_UNIT
                         : (type == GGML_TYPE_AIT35V) ? AIT35V_DEFAULT_UNIT
                         :                              AIT175V_DEFAULT_UNIT;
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

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    cudaEventRecord(ev0);

    float * d_x = nullptr, * d_cw = nullptr, * d_sc = nullptr;
    uint8_t * d_w = nullptr;
    int rc = 0;
    auto cu_ok = [&](cudaError_t e) { if (e != cudaSuccess) { rc = -10; return false; } return true; };

    if (!cu_ok(cudaMalloc(&d_x, x_rot.size() * sizeof(float))) ||
        !cu_ok(cudaMalloc(&d_sc, d_init.size() * sizeof(float))) ||
        !cu_ok(cudaMalloc(&d_w, dst_nbytes)) ||
        !cu_ok(cudaMemset(d_w, 0, dst_nbytes)) ||
        !cu_ok(cudaMemcpy(d_x, x_rot.data(), x_rot.size() * sizeof(float), cudaMemcpyHostToDevice)) ||
        !cu_ok(cudaMemcpy(d_sc, d_init.data(), d_init.size() * sizeof(float), cudaMemcpyHostToDevice))) {
        goto done;
    }
    if (cw_h) {
        if (!cu_ok(cudaMalloc(&d_cw, (size_t) K * sizeof(float))) ||
            !cu_ok(cudaMemcpy(d_cw, cw_h, (size_t) K * sizeof(float), cudaMemcpyHostToDevice))) {
            goto done;
        }
    }

    if (type == GGML_TYPE_AIT2V) {
        // Chunk rows so backtrack buffer stays bounded (< 512 MB).
        constexpr int M_BEAM = 256, T_PER_P = 4, ITERS_THR = 12;
        constexpr int NC = M_BEAM * T_PER_P;
        const size_t smem = (size_t) M_BEAM * (2 * 4 + 2 * 4) + (size_t) NC * (4 + 4 + 2 + 1);
        const int n_steps = (int) (K / 4);
        const int64_t chunk = std::max<int64_t>(16, std::min<int64_t>(M, ((512LL << 20) / ((int64_t) n_steps * M_BEAM * 3)) & ~15LL));
        uint16_t * d_bp_p = nullptr; uint8_t * d_bp_b = nullptr;
        if (cu_ok(cudaMalloc(&d_bp_p, (size_t) chunk * n_steps * M_BEAM * sizeof(uint16_t))) &&
            cu_ok(cudaMalloc(&d_bp_b, (size_t) chunk * n_steps * M_BEAM * sizeof(uint8_t)))) {
            for (int64_t r0 = 0; r0 < M && rc == 0; r0 += chunk) {
                const int nr = (int) std::min<int64_t>(chunk, M - r0);
                uint8_t * d_ws = d_w + (size_t) (r0 / 16) * sb;
                k_ait2v_enc_beam<M_BEAM, T_PER_P, ITERS_THR><<<nr, 256, smem>>>(
                    d_x + (size_t) r0 * K, d_cw, d_sc + r0, d_ws, nr, (int) K, d_bp_p, d_bp_b);
                if (!cu_ok(cudaGetLastError())) break;
                if (!cu_ok(cudaDeviceSynchronize())) break;
            }
        }
        cudaFree(d_bp_p); cudaFree(d_bp_b);
    } else if (type == GGML_TYPE_AIT25V) {
        const int R = ggml_aitvl_ring_k(K);
        const int n_blk = (int) (K / R), steps = R / 2;
        const size_t bp_per_row = (size_t) n_blk * (size_t) steps * 2048u;
        const int64_t chunk = std::max<int64_t>(16, std::min<int64_t>(M, ((512LL << 20) / (int64_t) bp_per_row) & ~15LL));
        uint8_t * d_bp = nullptr;
        if (cu_ok(cudaMalloc(&d_bp, (size_t) chunk * bp_per_row))) {
            for (int64_t r0 = 0; r0 < M && rc == 0; r0 += chunk) {
                const int nr = (int) std::min<int64_t>(chunk, M - r0);
                uint8_t * d_ws = d_w + (size_t) (r0 / 16) * sb;
                if (R == 512) {
                    k_ait25v_enc_tb<512><<<nr * n_blk, 256>>>(d_x + (size_t) r0 * K, d_cw, d_sc + (size_t) r0 * n_seg, d_ws, d_bp, nr, (int) K, n_seg);
                } else {
                    k_ait25v_enc_tb<256><<<nr * n_blk, 256>>>(d_x + (size_t) r0 * K, d_cw, d_sc + (size_t) r0 * n_seg, d_ws, d_bp, nr, (int) K, n_seg);
                }
                if (!cu_ok(cudaGetLastError())) break;
                if (!cu_ok(cudaDeviceSynchronize())) break;
            }
            if (rc == 0) {
                k_ait25v_refit_scales<<<(int) ((M * n_seg + 127) / 128), 128>>>(d_x, d_cw, d_sc, d_w, (int) M, (int) K, n_seg);
                cu_ok(cudaGetLastError());
            }
        }
        cudaFree(d_bp);
    } else if (type == GGML_TYPE_AIT3V) {
        constexpr int M_BEAM = 256, T_PER_P = 4, NC = M_BEAM * T_PER_P;
        const size_t smem = (size_t) M_BEAM * (2 * 4 + 2 * 4) + (size_t) NC * (4 + 4 + 2 + 1);
        const int R = ggml_aitvl_ring_k(K);
        const int n_blk = (int) (K / R), n_steps = R / 4;
        const size_t bp_per_row = (size_t) n_blk * (size_t) n_steps * M_BEAM * 3u;
        const int64_t chunk = std::max<int64_t>(16, std::min<int64_t>(M, ((512LL << 20) / (int64_t) bp_per_row) & ~15LL));
        uint16_t * d_bp_p = nullptr; uint8_t * d_bp_b = nullptr;
        if (cu_ok(cudaMalloc(&d_bp_p, (size_t) chunk * n_blk * n_steps * M_BEAM * sizeof(uint16_t))) &&
            cu_ok(cudaMalloc(&d_bp_b, (size_t) chunk * n_blk * n_steps * M_BEAM * sizeof(uint8_t)))) {
            for (int64_t r0 = 0; r0 < M && rc == 0; r0 += chunk) {
                const int nr = (int) std::min<int64_t>(chunk, M - r0);
                uint8_t * d_ws = d_w + (size_t) (r0 / 16) * sb;
                if (R == 512) {
                    k_ait3v_enc_tb<512, M_BEAM, T_PER_P><<<nr * n_blk, 256, smem>>>(
                        d_x + (size_t) r0 * K, d_cw, d_sc + r0, d_ws, d_bp_p, d_bp_b, nr, (int) K);
                } else {
                    k_ait3v_enc_tb<256, M_BEAM, T_PER_P><<<nr * n_blk, 256, smem>>>(
                        d_x + (size_t) r0 * K, d_cw, d_sc + r0, d_ws, d_bp_p, d_bp_b, nr, (int) K);
                }
                if (!cu_ok(cudaGetLastError())) break;
                if (!cu_ok(cudaDeviceSynchronize())) break;
            }
            if (rc == 0) {
                k_ait3v_refit_scales<<<(int) ((M + 127) / 128), 128>>>(d_x, d_cw, d_sc, d_w, (int) M, (int) K);
                cu_ok(cudaGetLastError());
            }
        }
        cudaFree(d_bp_p); cudaFree(d_bp_b);
    } else if (type == GGML_TYPE_AIT35V) {
        const int R = ggml_aitvl_ring_k(K);
        const int n_blk = (int) (K / R), steps = R / 2;
        const size_t bp_per_row = (size_t) n_blk * (size_t) steps * 2048u;
        const int64_t chunk = std::max<int64_t>(16, std::min<int64_t>(M, ((512LL << 20) / (int64_t) bp_per_row) & ~15LL));
        uint8_t * d_bp = nullptr;
        if (cu_ok(cudaMalloc(&d_bp, (size_t) chunk * bp_per_row))) {
            for (int64_t r0 = 0; r0 < M && rc == 0; r0 += chunk) {
                const int nr = (int) std::min<int64_t>(chunk, M - r0);
                uint8_t * d_ws = d_w + (size_t) (r0 / 16) * sb;
                if (R == 512) {
                    k_ait35v_enc_tb<512><<<nr * n_blk, 256>>>(d_x + (size_t) r0 * K, d_cw, d_sc + r0, d_ws, d_bp, nr, (int) K);
                } else {
                    k_ait35v_enc_tb<256><<<nr * n_blk, 256>>>(d_x + (size_t) r0 * K, d_cw, d_sc + r0, d_ws, d_bp, nr, (int) K);
                }
                if (!cu_ok(cudaGetLastError())) break;
                if (!cu_ok(cudaDeviceSynchronize())) break;
            }
            if (rc == 0) {
                k_ait35v_refit_scales<<<(int) ((M + 127) / 128), 128>>>(d_x, d_cw, d_sc, d_w, (int) M, (int) K);
                cu_ok(cudaGetLastError());
            }
        }
        cudaFree(d_bp);
    } else if (type == GGML_TYPE_AIT175V) {
        constexpr size_t S = 1u << (AIT175V_L_BITS - 3); // 131,072
        const size_t n_steps = (size_t) (K / 4);
        const size_t bp_per_row = n_steps * S;
        const size_t dp_per_row = 2u * S * sizeof(float);
        const size_t row_scratch = bp_per_row + dp_per_row;
        const int64_t budget = 2048LL << 20; // 2 GiB bounded DP + backpointer budget
        if ((int64_t) row_scratch > budget) {
            rc = -20;
        } else {
            const int64_t chunk = std::max<int64_t>(1, std::min<int64_t>(M, budget / (int64_t) row_scratch));
            uint8_t * d_bp = nullptr;
            float   * d_dp = nullptr;
            if (cu_ok(cudaMalloc(&d_bp, (size_t) chunk * bp_per_row)) &&
                cu_ok(cudaMalloc(&d_dp, (size_t) chunk * dp_per_row))) {
                for (int64_t r0 = 0; r0 < M && rc == 0; r0 += chunk) {
                    const int nr = (int) std::min<int64_t>(chunk, M - r0);
                    k_ait175v_enc_lin<<<nr, 256>>>(d_x, d_cw, d_sc, d_w, d_bp, d_dp, (int) M, (int) K, (int) r0);
                    if (!cu_ok(cudaGetLastError())) break;
                    if (!cu_ok(cudaDeviceSynchronize())) break;
                }
            }
            cudaFree(d_bp);
            cudaFree(d_dp);
        }
    } else {
        rc = -1;
    }

    if (rc == 0) {
        cu_ok(cudaMemcpy(dst_host, d_w, dst_nbytes, cudaMemcpyDeviceToHost));
    }

done:
    cudaEventRecord(ev1);
    cudaEventSynchronize(ev1);
    if (elapsed_ms) cudaEventElapsedTime(elapsed_ms, ev0, ev1);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_x); cudaFree(d_cw); cudaFree(d_sc); cudaFree(d_w);
    (void) opts;
    return rc;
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
    if (!row_plan || row_plan->U_O.empty() || row_plan->M != M) {
        return aitvl_cuda_encode_tensor_ex(type, W_host, M, K, col_plan, pis_host, opts, dst_host, dst_nbytes, elapsed_ms);
    }
    const size_t sb = ggml_aitvl_slab_nbytes(type, K);
    if (!W_host || !dst_host || sb == 0 || M <= 0 || (M % AITVL_SLAB_ROWS) != 0) return 1;
    if (dst_nbytes != (size_t) (M / AITVL_SLAB_ROWS) * sb) return 2;

    std::vector<float> W_s((size_t) M * (size_t) K);
    for (int64_t r = 0; r < M; ++r) {
        const float * wr = W_host + (size_t) r * (size_t) K;
        float * xr = W_s.data() + (size_t) r * (size_t) K;
        for (int64_t c = 0; c < K; ++c) {
            xr[c] = pis_host ? wr[c] * ((pis_host[c] != 0.0f) ? (1.0f / pis_host[c]) : 1.0f) : wr[c];
        }
    }
    const int64_t br = std::max<int64_t>(AITVL_SLAB_ROWS, (row_plan->br / AITVL_SLAB_ROWS) * AITVL_SLAB_ROWS);
    float * d_X = nullptr, * d_Uo = nullptr, * d_E = nullptr;
    int rc = 0;
    float total_ms = 0.0f;
    std::vector<float> X_blk, Q;
    if (cudaMalloc(&d_X, (size_t) M * (size_t) K * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_Uo, (size_t) M * (size_t) M * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_E, (size_t) br * (size_t) K * sizeof(float)) != cudaSuccess ||
        cudaMemcpy(d_X, W_s.data(), (size_t) M * (size_t) K * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_Uo, row_plan->U_O.data(), (size_t) M * (size_t) M * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        rc = 10;
    }
    for (int64_t r0 = 0; r0 < M && rc == 0; r0 += br) {
        const int64_t nr = std::min<int64_t>(br, M - r0);
        const int64_t r_next = r0 + nr;
        uint8_t * dst_blk = dst_host + (size_t) (r0 / AITVL_SLAB_ROWS) * sb;
        X_blk.resize((size_t) nr * (size_t) K);
        if (cudaMemcpy(X_blk.data(), d_X + (size_t) r0 * (size_t) K, X_blk.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            rc = 10; break;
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
        rc = aitvl_cuda_encode_tensor_ex(type, X_blk.data(), nr, K, col_plan, nullptr, sub_opts,
                                         dst_blk, (size_t) (nr / AITVL_SLAB_ROWS) * sb, &blk_ms);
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
        if (cudaMemcpy(d_E, Q.data(), Q.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            rc = 10; break;
        }
        const int64_t rem = M - r_next;
        const dim3 grid((unsigned) ((K + 255) / 256), (unsigned) std::min<int64_t>(rem, 1024));
        k_aitvl_row_feedback<<<grid, 256>>>(d_X + (size_t) r_next * K, d_Uo + (size_t) r0 * M + r_next, d_E, M, K, nr, rem);
        if (cudaGetLastError() != cudaSuccess) { rc = 10; break; }
    }
    cudaFree(d_X); cudaFree(d_Uo); cudaFree(d_E);
    if (elapsed_ms) *elapsed_ms = total_ms;
    return rc;
}
