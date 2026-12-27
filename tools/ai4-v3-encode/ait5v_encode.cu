// =================================================================================================
// Ampere CUDA Encoder for GGML_TYPE_AIT5V_U2_512 (type 132, 5.03125 bpw) and
// GGML_TYPE_AIT4V_U2_512 (type 133, 4.03125 bpw), 16x512 slabs
//   - Midpoint-rolled 2-pass tail-biting beam Viterbi (L=32, V=4, k_c=8, f_bits in {2,3}, r512=128 steps)
//   - Fits strictly inside <= 48 KiB static SMEM (zero opt-in SMEM, 0 B spills, 2 CTAs/SM on sm_86)
//   - Integrates with ai4_v3_hess_plan inter-block LDLQ and exact FP16 row-scale refit
// =================================================================================================

#include "ait5v_encode.h"
#include "ggml-ai4.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#ifdef GGML_USE_CUDA
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

static inline uint16_t ait5v_enc_f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t) ((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;
        mant |= 0x800000u;
        const uint32_t shift = (uint32_t) (14 - exp);
        const uint32_t half_bit = 1u << (shift - 1u);
        uint32_t m = (mant + half_bit - 1u + ((mant >> shift) & 1u)) >> shift;
        return (uint16_t) (sign | m);
    }
    if (exp >= 31) {
        return (uint16_t) (sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    const uint32_t round_up = (mant & 0x1FFFu) > 0x1000u || ((mant & 0x1FFFu) == 0x1000u && ((mant >> 13) & 1u));
    uint32_t h = sign | ((uint32_t) exp << 10) | (mant >> 13);
    if (round_up) ++h;
    return (uint16_t) h;
}

static inline float ait5v_enc_f16_to_f32(uint16_t h) {
    return ai4_fp16_to_fp32(h);
}

#ifdef GGML_USE_CUDA

namespace ait5v_enc_gpu {

static constexpr int ENC_NT       = 256;
static constexpr int ENC_MAX_K    = 1024;
static constexpr int ENC_MAX_CAND = 2048; // power-of-2 bitonic sort strictly inside <= 48 KiB SMEM!
static constexpr int ENC_NSTEPS   = AIT5V_STEPS_PER_BLOCK; // 128

// F_BITS = 3 -> AIT5V_U2_512, F_BITS = 2 -> AIT4V_U2_512 (same coarse ring, sc = 3)
template <int F_BITS>
static constexpr __host__ __device__ int enc_n_fine() {
    static_assert(F_BITS == 2 || F_BITS == 3, "F_BITS in {2,3}");
    return 1 << F_BITS;
}

template <int F_BITS>
static constexpr __host__ __device__ int enc_delta() {
    return F_BITS == 2 ? AIT4V_DELTA : AIT5V_DELTA;
}

template <int F_BITS>
static constexpr __host__ __device__ float enc_centre() {
    return F_BITS == 2 ? AIT4V_CENTRE : AIT5V_CENTRE;
}

template <int F_BITS>
static constexpr __host__ __device__ float enc_def_unit() {
    return F_BITS == 2 ? AIT4V_DEFAULT_UNIT : AIT5V_DEFAULT_UNIT;
}

template <int F_BITS>
static constexpr __host__ __device__ int enc_fw_words() {
    return F_BITS == 2 ? AIT4V_FINE_ROW_WORDS : AIT5V_FINE_ROW_WORDS; // 32 or 48
}

template <int F_BITS>
static constexpr __host__ __device__ int enc_blk_bytes() {
    return F_BITS == 2 ? AIT4V_BLOCK_BYTES : AIT5V_BLOCK_BYTES; // 4128 or 5152
}

__constant__ static const uint32_t d_k0[4] = { AIT5V_K0_0, AIT5V_K0_1, AIT5V_K0_2, AIT5V_K0_3 };
__constant__ static const uint32_t d_k1[4] = { AIT5V_K1_0, AIT5V_K1_1, AIT5V_K1_2, AIT5V_K1_3 };

static __device__ __forceinline__ uint32_t dev_coarse_ih4(uint32_t s, int ph) {
    const uint32_t a  = s * d_k0[ph & 3];
    const uint32_t b  = s * d_k1[ph & 3];
    const uint32_t qa = a - 15u * ((a >> 4) & 0x0F0F0F0Fu);
    const uint32_t qb = b - 15u * ((b >> 4) & 0x0F0F0F0Fu);
    return qa + qb;
}

static __device__ __forceinline__ void bitonic_sort_u64(uint64_t * keys, int n) {
    int p = 1;
    while (p < n) p <<= 1;
    const int tid = threadIdx.x;
    for (int i = n + tid; i < p; i += ENC_NT) {
        keys[i] = ~0ull;
    }
    __syncthreads();
    for (int k = 2; k <= p; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < p; i += ENC_NT) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const uint64_t a = keys[i];
                    const uint64_t b = keys[ixj];
                    const bool asc = ((i & k) == 0);
                    if ((asc && a > b) || (!asc && a < b)) {
                        keys[i]   = b;
                        keys[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Single midpoint-rolled beam Viterbi pass per CTA (1 CTA = 1 row of 512 rotated weights).
// Uses strictly <= 44 KiB static SMEM (2 CTAs/SM on RTX 3090, 0 B spills!).
template <int F_BITS>
static __global__ void __launch_bounds__(ENC_NT, 2) k_aitv_enc_beam_pass(
        const float    * __restrict__ Y_rows,   // [B, 512]
        const float    * __restrict__ col_w,    // [512] or nullptr (uniform 1.0)
        const float    * __restrict__ d_scales, // [B]
        const uint32_t * __restrict__ start_g,  // [B] or nullptr (0)
        const uint32_t * __restrict__ end_g,    // [B] or nullptr (unconstrained)
        int B, int K_beam, int roll_steps,
        uint32_t * __restrict__ g_cost_all,     // [B * K_beam * 256]
        uint32_t * __restrict__ g_tag_all,      // [B * K_beam * 256]
        uint32_t * __restrict__ hist_s_all,     // [B * 128 * K_beam]
        uint16_t * __restrict__ hist_p_all,     // [B * 128 * K_beam]
        uint32_t * __restrict__ mid_g_out,      // [B] (nullable, Pass 1)
        uint8_t  * __restrict__ syms_out,       // [B * 128] (nullable, Pass 2)
        float    * __restrict__ cost_out) {     // [B] (nullable)
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;

    // Static SMEM layout: 43,776 B <= 48 KiB (zero opt-in SMEM needed!)
    __shared__ uint64_t s_keys[ENC_MAX_CAND];     // 16,384 B
    __shared__ uint32_t s_cand_u[ENC_MAX_CAND];   //  8,192 B
    __shared__ uint32_t s_cand_tag[ENC_MAX_CAND]; //  8,192 B
    __shared__ uint32_t s_bG[ENC_MAX_K];          //  4,096 B
    __shared__ float    s_bM[ENC_MAX_K];          //  4,096 B
    __shared__ float    s_tab[4][64];             //  1,024 B
    __shared__ uint32_t s_hist[256];              //  1,024 B
    __shared__ uint32_t s_red[ENC_NT];            //  1,024 B
    __shared__ uint32_t s_meta[16];               //     64 B

    const float * xb = Y_rows + (size_t) b * AIT5V_BLOCK_K;
    const float d_sc = d_scales[b];
    if (!(d_sc > 0.0f)) {
        if (tid == 0) {
            if (mid_g_out) mid_g_out[b] = 0u;
            if (cost_out)  cost_out[b]  = 0.0f;
        }
        if (syms_out && tid < ENC_NSTEPS) syms_out[(size_t) b * ENC_NSTEPS + tid] = 0u;
        return;
    }

    const size_t max_tr = (size_t) K_beam * 256u;
    uint32_t * g_cost = g_cost_all + (size_t) b * max_tr;
    uint32_t * g_tag  = g_tag_all  + (size_t) b * max_tr;
    uint32_t * hist_s = hist_s_all + (size_t) b * ENC_NSTEPS * (size_t) K_beam;
    uint16_t * hist_p = hist_p_all + (size_t) b * ENC_NSTEPS * (size_t) K_beam;

    const uint32_t g0 = start_g ? (start_g[b] & 0x00FFFFFFu) : 0u;
    const bool has_end = (end_g != nullptr);
    const uint32_t ge = has_end ? (end_g[b] & 0x00FFFFFFu) : 0u;

    if (tid == 0) {
        s_bG[0]   = g0;
        s_bM[0]   = 0.0f;
        s_meta[0] = 1u; // Kcur
    }
    __syncthreads();

    for (int t = 0; t < ENC_NSTEPS; ++t) {
        const int tx = (t + roll_steps) & 127;
        const int ph = tx & 3;

        // 1. Precompute exact min-over-fine error LUT for all 4 lanes x 61 coarse levels
        if (tid < 244) {
            const int v = tid / 61;
            const int c = tid - v * 61;
            const float xv = xb[4 * tx + v];
            const float wv = col_w ? col_w[4 * tx + v] : 1.0f;
            const int bq   = AIT5V_SC * c;
            float best_e   = 1e30f;
#pragma unroll
            for (int f = 0; f < enc_n_fine<F_BITS>(); ++f) {
                const float qf = (float) (bq + enc_delta<F_BITS>() * f) - enc_centre<F_BITS>();
                const float df = xv - qf * d_sc;
                const float er = wv * df * df;
                if (er < best_e) best_e = er;
            }
            s_tab[v][c] = best_e;
        }
        __syncthreads();

        // Exact lower bound min_e = sum_v min_c s_tab[v][c] for early slot pruning
        if (tid < 4) {
            float mv = s_tab[tid][0];
            for (int c = 1; c < 61; ++c) {
                if (s_tab[tid][c] < mv) mv = s_tab[tid][c];
            }
            s_red[tid] = __float_as_uint(mv);
        }
        __syncthreads();
        const float min_e = __uint_as_float(s_red[0]) + __uint_as_float(s_red[1])
                          + __uint_as_float(s_red[2]) + __uint_as_float(s_red[3]);

        const int Kcur = (int) s_meta[0];
        int c_bits = 0;
        uint32_t forced_low = 0u;
        if (has_end) {
            const int rem_bits = ((ENC_NSTEPS - 1) - t) * 8;
            if (rem_bits < 24) {
                c_bits = 24 - rem_bits;
                if (c_bits > 8) c_bits = 8;
                forced_low = (ge >> rem_bits) & ((1u << c_bits) - 1u);
            }
        }
        const int ns_bits = 8 - c_bits;
        const int ns      = 1 << ns_bits;
        const int N_trans = Kcur * ns;

        // 2. Select exact top K_over <= ENC_MAX_CAND via 2-stage bounded filter:
        //    K_beam + 128 gives >=128 spare slots for 24-bit suffix dedup (<0.05 expected collisions)
        //    while keeping the S0=8 (2048-entry) SMEM seed tight for both K=512 and K=1024.
        const int max_cand_k = (K_beam + 128 < ENC_MAX_CAND) ? (K_beam + 128) : ENC_MAX_CAND;
        const int K_over = (N_trans < max_cand_k) ? N_trans : max_cand_k;
        if (N_trans <= K_over) {
            for (int i = tid; i < N_trans; i += ENC_NT) {
                const int slot = i >> ns_bits;
                const uint32_t si  = (uint32_t) (i & (ns - 1));
                const uint32_t sym = (si << c_bits) | forced_low;
                const uint32_t s   = (s_bG[slot] << 8) | sym;
                const uint32_t cw  = dev_coarse_ih4(s, ph);
                const float step_e = s_tab[0][ cw        & 0xFFu]
                                   + s_tab[1][(cw >>  8) & 0xFFu]
                                   + s_tab[2][(cw >> 16) & 0xFFu]
                                   + s_tab[3][(cw >> 24) & 0xFFu];
                s_cand_u[i]   = __float_as_uint(s_bM[slot] + step_e);
                s_cand_tag[i] = ((uint32_t) slot << 8) | sym;
            }
            if (tid == 0) s_meta[5] = (uint32_t) N_trans;
            __syncthreads();
        } else {
            // Stage A: Evaluate best S0 slots (N0 = S0 * ns <= 2048) purely in SMEM to get exact u_bound
            const int S0_cap = ENC_MAX_CAND >> ns_bits;
            const int S0 = (Kcur < S0_cap) ? Kcur : S0_cap;
            const int N0 = S0 * ns;
            for (int i = tid; i < N0; i += ENC_NT) {
                const int slot = i >> ns_bits;
                const uint32_t si  = (uint32_t) (i & (ns - 1));
                const uint32_t sym = (si << c_bits) | forced_low;
                const uint32_t s   = (s_bG[slot] << 8) | sym;
                const uint32_t cw  = dev_coarse_ih4(s, ph);
                const float step_e = s_tab[0][ cw        & 0xFFu]
                                   + s_tab[1][(cw >>  8) & 0xFFu]
                                   + s_tab[2][(cw >> 16) & 0xFFu]
                                   + s_tab[3][(cw >> 24) & 0xFFu];
                const uint32_t u = __float_as_uint(s_bM[slot] + step_e);
                s_keys[i] = ((uint64_t) u << 12) | (uint64_t) i;
            }
            __syncthreads();
            bitonic_sort_u64(s_keys, N0);

            const uint32_t u_bound = (uint32_t) (s_keys[K_over - 1] >> 12);
            const float    f_bound = __uint_as_float(u_bound);
            uint32_t l_min = (uint32_t) (s_keys[0] >> 12);

            for (int k = tid; k < K_over; k += ENC_NT) {
                const uint64_t kv  = s_keys[k];
                const uint32_t idx = (uint32_t) (kv & 0xFFFu);
                const int slot = (int) (idx >> ns_bits);
                const uint32_t si  = idx & (uint32_t) (ns - 1);
                const uint32_t sym = (si << c_bits) | forced_low;
                g_cost[k] = (uint32_t) (kv >> 12);
                g_tag[k]  = ((uint32_t) slot << 8) | sym;
            }
            if (tid == 0) s_meta[7] = (uint32_t) K_over;
            __syncthreads();

            // Stage B: Stream remaining slots S0..Kcur-1 with early exit & warp-aggregated filtering
            const int lane = tid & 31;
            const unsigned lane_lt_mask = (1u << lane) - 1u;
            const float min_e_safe = min_e * 0.999999f;
            if (ns == ENC_NT) {
                const uint32_t sym = (uint32_t) tid;
                for (int slot = S0; slot < Kcur; ++slot) {
                    const float bm = s_bM[slot];
                    if (bm + min_e_safe >= f_bound) break;
                    const uint32_t s  = (s_bG[slot] << 8) | sym;
                    const uint32_t cw = dev_coarse_ih4(s, ph);
                    const float step_e = s_tab[0][ cw        & 0xFFu]
                                       + s_tab[1][(cw >>  8) & 0xFFu]
                                       + s_tab[2][(cw >> 16) & 0xFFu]
                                       + s_tab[3][(cw >> 24) & 0xFFu];
                    const uint32_t u = __float_as_uint(bm + step_e);
                    const bool keep = (u < u_bound);
                    const unsigned mask = __ballot_sync(0xFFFFFFFFu, keep);
                    if (mask) {
                        if (keep && u < l_min) l_min = u;
                        uint32_t base = 0u;
                        if (lane == 0) base = atomicAdd(&s_meta[7], (uint32_t) __popc(mask));
                        base = __shfl_sync(0xFFFFFFFFu, base, 0);
                        if (keep) {
                            const uint32_t pos = base + (uint32_t) __popc(mask & lane_lt_mask);
                            g_cost[pos] = u;
                            g_tag[pos]  = ((uint32_t) slot << 8) | sym;
                        }
                    }
                }
            } else {
                for (int i = N0 + tid; i < N_trans; i += ENC_NT) {
                    const int slot = i >> ns_bits;
                    const uint32_t si  = (uint32_t) (i & (ns - 1));
                    const uint32_t sym = (si << c_bits) | forced_low;
                    const uint32_t s   = (s_bG[slot] << 8) | sym;
                    const uint32_t cw  = dev_coarse_ih4(s, ph);
                    const float step_e = s_tab[0][ cw        & 0xFFu]
                                       + s_tab[1][(cw >>  8) & 0xFFu]
                                       + s_tab[2][(cw >> 16) & 0xFFu]
                                       + s_tab[3][(cw >> 24) & 0xFFu];
                    const uint32_t u = __float_as_uint(s_bM[slot] + step_e);
                    if (u < u_bound) {
                        if (u < l_min) l_min = u;
                        const uint32_t pos = atomicAdd(&s_meta[7], 1u);
                        g_cost[pos] = u;
                        g_tag[pos]  = ((uint32_t) slot << 8) | sym;
                    }
                }
            }
            __syncthreads();

            // Stage C: Select exact top K_over from the compact L2-resident filtered buffer
            const int n_filt = (int) s_meta[7];
            if (n_filt <= K_over) {
                for (int i = tid; i < n_filt; i += ENC_NT) {
                    s_cand_u[i]   = g_cost[i];
                    s_cand_tag[i] = g_tag[i];
                }
                if (tid == 0) s_meta[5] = (uint32_t) n_filt;
                __syncthreads();
            } else if (n_filt <= ENC_MAX_CAND) {
                for (int i = tid; i < n_filt; i += ENC_NT) {
                    s_keys[i] = ((uint64_t) g_cost[i] << 12) | (uint64_t) i;
                }
                __syncthreads();
                bitonic_sort_u64(s_keys, n_filt);
                for (int k = tid; k < K_over; k += ENC_NT) {
                    const uint64_t kv = s_keys[k];
                    const uint32_t idx = (uint32_t) (kv & 0xFFFu);
                    s_cand_u[k]   = (uint32_t) (kv >> 12);
                    s_cand_tag[k] = g_tag[idx];
                }
                if (tid == 0) s_meta[5] = (uint32_t) K_over;
                __syncthreads();
            } else {
                s_red[tid] = l_min;
                __syncthreads();
                for (int off = ENC_NT >> 1; off > 0; off >>= 1) {
                    if (tid < off && s_red[tid + off] < s_red[tid]) s_red[tid] = s_red[tid + off];
                    __syncthreads();
                }
                if (tid == 0) {
                    s_meta[3] = s_red[0]; // lo
                    s_meta[4] = u_bound;  // hi
                    s_meta[6] = (uint32_t) K_over; // need
                }
                __syncthreads();
                for (int pass = 0; pass < 4; ++pass) {
                    const uint32_t lo = s_meta[3];
                    const uint32_t hi = s_meta[4];
                    const int sh = (3 - pass) * 8;
                    const uint32_t span = hi - lo;
                    if (span == 0u || (sh > 0 && span < (1u << sh))) {
                        continue;
                    }
                    s_hist[tid] = 0u;
                    __syncthreads();
                    for (int i = tid; i < n_filt; i += ENC_NT) {
                        const uint32_t u = g_cost[i];
                        if (u >= lo && u <= hi) {
                            const uint32_t bin = (u - lo) >> sh;
                            atomicAdd(&s_hist[bin < 256u ? bin : 255u], 1u);
                        }
                    }
                    __syncthreads();
                    if (tid == 0) {
                        uint32_t cum = 0u;
                        const uint32_t need = s_meta[6];
                        int bstar = 255;
                        for (int bb = 0; bb < 256; ++bb) {
                            if (cum + s_hist[bb] >= need) { bstar = bb; break; }
                            cum += s_hist[bb];
                        }
                        const uint32_t new_lo = lo + ((uint32_t) bstar << sh);
                        const uint64_t new_hi64 = (uint64_t) new_lo + ((sh == 0) ? 0ull : ((1ull << sh) - 1ull));
                        s_meta[3] = new_lo;
                        s_meta[4] = (new_hi64 > (uint64_t) hi) ? hi : (uint32_t) new_hi64;
                        s_meta[6] = need - cum;
                    }
                    __syncthreads();
                }
                const uint32_t u_th = s_meta[3];
                if (tid == 0) s_meta[7] = 0u;
                __syncthreads();
                for (int i = tid; i < n_filt; i += ENC_NT) {
                    const uint32_t u = g_cost[i];
                    if (u < u_th) {
                        const uint32_t pos = atomicAdd(&s_meta[7], 1u);
                        if (pos < (uint32_t) K_over) {
                            s_cand_u[pos]   = u;
                            s_cand_tag[pos] = g_tag[i];
                        }
                    }
                }
                // Every thread reads the count before any tie pass can increment it again.
                __syncthreads();
                const bool need_ties = (s_meta[7] < (uint32_t) K_over);
                __syncthreads();
                if (need_ties) {
                    for (int i = tid; i < n_filt; i += ENC_NT) {
                        const uint32_t u = g_cost[i];
                        if (u == u_th) {
                            const uint32_t pos = atomicAdd(&s_meta[7], 1u);
                            if (pos < (uint32_t) K_over) {
                                s_cand_u[pos]   = u;
                                s_cand_tag[pos] = g_tag[i];
                            }
                        }
                    }
                    __syncthreads();
                }
                if (tid == 0) {
                    s_meta[5] = (s_meta[7] < (uint32_t) K_over) ? s_meta[7] : (uint32_t) K_over;
                }
                __syncthreads();
            }
        }

        // 3. Deduplicate candidates by 24-bit suffix g = s & 0xFFFFFFu (keep min cost per unique g)
        const int m = (int) s_meta[5];
        for (int i = tid; i < m; i += ENC_NT) {
            const uint32_t tag = s_cand_tag[i];
            const uint32_t g   = ((s_bG[tag >> 8] << 8) | (tag & 0xFFu)) & 0x00FFFFFFu;
            // Key packs (g [24b], cost_u32 [32b] -> wait: 24+32+11 > 64 -> pack (g [24b], u>>4 [28b], idx [12b])!
            // Or sort by (g, idx) and scan each tiny g-run (avg length 1.0001 for 24-bit g!)
            s_keys[i] = ((uint64_t) g << 12) | (uint64_t) i;
        }
        __syncthreads();
        bitonic_sort_u64(s_keys, m);

        for (int i = tid; i < m; i += ENC_NT) {
            const uint32_t gi = (uint32_t) (s_keys[i] >> 12);
            const bool is_head = (i == 0) || ((uint32_t) (s_keys[i - 1] >> 12) != gi);
            if (is_head) {
                uint32_t best_idx = (uint32_t) (s_keys[i] & 0xFFFu);
                uint32_t best_u   = s_cand_u[best_idx];
                int j = i + 1;
                while (j < m && (uint32_t) (s_keys[j] >> 12) == gi) {
                    const uint32_t idxj = (uint32_t) (s_keys[j] & 0xFFFu);
                    const uint32_t uj   = s_cand_u[idxj];
                    if (uj < best_u) {
                        best_u   = uj;
                        best_idx = idxj;
                    }
                    ++j;
                }
                g_cost[i] = best_u;
                g_tag[i]  = best_idx;
            } else {
                g_cost[i] = 0xFFFFFFFFu;
                g_tag[i]  = 0u;
            }
        }
        __syncthreads();

        // 4. Sort unique g survivors by exact IEEE float cost (u32) and keep top K_beam
        for (int i = tid; i < m; i += ENC_NT) {
            const uint32_t u = g_cost[i];
            s_keys[i] = (u == 0xFFFFFFFFu) ? ~0ull : (((uint64_t) u << 12) | (uint64_t) g_tag[i]);
        }
        __syncthreads();
        bitonic_sort_u64(s_keys, m);

        const int Knext = (m < K_beam) ? m : K_beam;
        if (tid == 0) s_meta[8] = 0u;
        __syncthreads();
        // Stage next (g, u) into dead s_cand_u[0..1023] / s_cand_u[1024..2047] before overwriting s_bG/s_bM
        // to avoid any in-place read-after-write race on s_bG[slot]!
        for (int k = tid; k < Knext; k += ENC_NT) {
            const uint64_t kv = s_keys[k];
            if (kv != ~0ull) {
                const uint32_t u    = (uint32_t) (kv >> 12);
                const uint32_t idx  = (uint32_t) (kv & 0xFFFu);
                const uint32_t tag  = s_cand_tag[idx];
                const uint32_t slot = tag >> 8;
                const uint32_t sym  = tag & 0xFFu;
                const uint32_t s    = (s_bG[slot] << 8) | sym;
                s_cand_u[k]         = s & 0x00FFFFFFu;
                s_cand_u[1024 + k]  = u;
                hist_s[(size_t) t * (size_t) K_beam + (size_t) k] = s;
                hist_p[(size_t) t * (size_t) K_beam + (size_t) k] = (uint16_t) slot;
                atomicMax(&s_meta[8], (uint32_t) (k + 1));
            }
        }
        __syncthreads();
        const int Klive = (int) s_meta[8];
        for (int k = tid; k < Klive; k += ENC_NT) {
            s_bG[k] = s_cand_u[k];
            s_bM[k] = __uint_as_float(s_cand_u[1024 + k]);
        }
        if (tid == 0) s_meta[0] = (uint32_t) Klive;
        __syncthreads();
    }

    if (tid == 0) {
        const float final_c = (s_meta[0] > 0u) ? s_bM[0] : 1e30f;
        if (cost_out) cost_out[b] = final_c;
        int cur = 0;
        const int mid_step = (ENC_NSTEPS / 2) - 1;
        for (int t = ENC_NSTEPS - 1; t >= 0; --t) {
            const uint32_t s = hist_s[(size_t) t * (size_t) K_beam + (size_t) cur];
            if (t == mid_step && mid_g_out) {
                mid_g_out[b] = s & 0x00FFFFFFu;
            }
            if (syms_out) {
                const int tx = (t + roll_steps) & 127;
                syms_out[(size_t) b * ENC_NSTEPS + (size_t) tx] = (uint8_t) (s & 0xFFu);
            }
            cur = (int) hist_p[(size_t) t * (size_t) K_beam + (size_t) cur];
        }
    }
}

// Tiled 16x16 GPU GEMM for inter-512 LDLQ feedback:
//   Y_blk[r, c] += sum_{k=0..prev_K-1} E_all[(r0 + r) * ld_e + k] * U_panel[k * 512 + c]
static __global__ void k_ait5v_ldlq_accum(
        const float * __restrict__ E_base,   // [B, ld_e], first prev_K cols valid
        const float * __restrict__ U_panel,  // [prev_K, 512]
        float       * __restrict__ Y_rows,   // [B, 512]
        int B, int prev_K, int64_t ld_e) {
    __shared__ float sA[16][17];
    __shared__ float sB[16][17];
    const int c = blockIdx.x * 16 + threadIdx.x;
    const int r = blockIdx.y * 16 + threadIdx.y;
    float acc = 0.0f;
    for (int k0 = 0; k0 < prev_K; k0 += 16) {
        const int ka = k0 + threadIdx.x;
        const int kb = k0 + threadIdx.y;
        sA[threadIdx.y][threadIdx.x] = (r < B && ka < prev_K) ? E_base[(size_t) r * (size_t) ld_e + (size_t) ka] : 0.0f;
        sB[threadIdx.y][threadIdx.x] = (kb < prev_K && c < AIT5V_BLOCK_K) ? U_panel[(size_t) kb * AIT5V_BLOCK_K + (size_t) c] : 0.0f;
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            acc = fmaf(sA[threadIdx.y][t], sB[t][threadIdx.x], acc);
        }
        __syncthreads();
    }
    if (r < B && c < AIT5V_BLOCK_K) {
        Y_rows[(size_t) r * AIT5V_BLOCK_K + (size_t) c] += acc;
    }
}

// Weighted RMS FP16 initial scale per row (1 CTA = 1 row, 128 threads x 4 coords)
template <int F_BITS>
static __global__ void k_aitv_init_scales(
        const float * __restrict__ Y_rows, // [B, 512]
        const float * __restrict__ col_w,  // [512] or nullptr
        int B,
        float * __restrict__ d_scales) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int s = threadIdx.x;
    __shared__ double s_ssq[128];
    __shared__ double s_wsum[128];
    const float * xb = Y_rows + (size_t) b * AIT5V_BLOCK_K;
    double lssq = 0.0, lw = 0.0;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const double xv = (double) xb[4 * s + e];
        const double wv = col_w ? (double) col_w[4 * s + e] : 1.0;
        lssq += wv * xv * xv;
        lw   += wv;
    }
    s_ssq[s]  = lssq;
    s_wsum[s] = lw;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if (s < off) {
            s_ssq[s]  += s_ssq[s + off];
            s_wsum[s] += s_wsum[s + off];
        }
        __syncthreads();
    }
    if (s == 0) {
        const double rms = (s_wsum[0] > 0.0) ? sqrt(s_ssq[0] / s_wsum[0]) : 0.0;
        if (rms <= 1e-12) {
            d_scales[b] = 0.0f;
        } else {
            const __half h = __float2half_rn((float) (rms * (double) enc_def_unit<F_BITS>()));
            float dc = __half2float(h);
            if (!(dc > 0.0f) || (__half_as_ushort(h) & 0x7C00u) == 0x7C00u) {
                dc = __half2float(__ushort_as_half(0x0001u));
            }
            d_scales[b] = dc;
        }
    }
}

// Pack coarse bytes + compute optimal planar fine (F_BITS bits) + exact weighted FP16 row-scale refit + output raw error W_raw - d*Q!
// 1 CTA (128 threads = 1 thread per step s in 0..127) per row!
template <int F_BITS>
static __global__ void __launch_bounds__(128) k_aitv_pack_and_refit(
        const float   * __restrict__ Y_rows,       // [B, 512] LDLQ-compensated targets
        const float   * __restrict__ W_raw_rows,   // [B, 512] original rotated weights (nullable -> Y_rows)
        const float   * __restrict__ col_w,        // [512] or nullptr
        const float   * __restrict__ d_scales,     // [B]
        const uint8_t * __restrict__ syms_in,      // [B, 128]
        int B,
        uint16_t * __restrict__ d_refit_u16,       // [B]
        uint32_t * __restrict__ coarse_out,        // [B, 32]
        uint32_t * __restrict__ fine_out,          // [B, enc_fw_words<F_BITS>()] (48 or 32)
        float    * __restrict__ E_out,             // [B, E_ld] (nullable, writes raw error W_raw - d*Q at col E_col0)
        int64_t E_ld, int64_t E_col0) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int s = threadIdx.x; // 0..127

    __shared__ uint8_t  s_sym[128];
    __shared__ uint32_t s_fstep[128];
    __shared__ double   s_num[128];
    __shared__ double   s_den[128];

    const float * xb = Y_rows + (size_t) b * AIT5V_BLOCK_K;
    const float * wb = W_raw_rows ? (W_raw_rows + (size_t) b * AIT5V_BLOCK_K) : xb;
    const float d_sc = d_scales[b];
    s_sym[s] = syms_in[(size_t) b * 128u + (size_t) s];
    __syncthreads();

    if (s < 32) {
        const uint32_t w = ((uint32_t) s_sym[4 * s + 0])
                         | ((uint32_t) s_sym[4 * s + 1] << 8)
                         | ((uint32_t) s_sym[4 * s + 2] << 16)
                         | ((uint32_t) s_sym[4 * s + 3] << 24);
        coarse_out[(size_t) b * 32u + (size_t) s] = w;
    }

    const uint32_t st = ((uint32_t) s_sym[(s - 3) & 127] << 24)
                      | ((uint32_t) s_sym[(s - 2) & 127] << 16)
                      | ((uint32_t) s_sym[(s - 1) & 127] << 8)
                      | ((uint32_t) s_sym[s]);
    const uint32_t cw = dev_coarse_ih4(st, s & 3);

    uint32_t f_pack = 0u;
    float q_loc[4];
    double loc_num = 0.0, loc_den = 0.0;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int c = (int) ((cw >> (8 * e)) & 0xFFu);
        const float xv = xb[4 * s + e];
        const float wv = col_w ? col_w[4 * s + e] : 1.0f;
        int best_f = 0;
        float best_e = 1e30f;
        float best_q = 0.0f;
#pragma unroll
        for (int f = 0; f < enc_n_fine<F_BITS>(); ++f) {
            const float qf = (float) (AIT5V_SC * c + enc_delta<F_BITS>() * f) - enc_centre<F_BITS>();
            const float df = xv - qf * d_sc;
            const float er = df * df;
            if (er < best_e) {
                best_e = er;
                best_f = f;
                best_q = qf;
            }
        }
        f_pack |= ((uint32_t) best_f << (8 * e));
        q_loc[e] = best_q;
        loc_num += (double) wv * (double) best_q * (double) xv;
        loc_den += (double) wv * (double) best_q * (double) best_q;
    }
    s_fstep[s] = f_pack;
    s_num[s]   = loc_num;
    s_den[s]   = loc_den;
    __syncthreads();

    // 16 threads pack the 16 planar fine groups (p0, p1 [, p2 for F_BITS == 3])
    if (s < 16) {
        constexpr int FW = enc_fw_words<F_BITS>();
        uint32_t p0 = 0u, p1 = 0u;
        const int base = s * 8;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            p0 |= ((s_fstep[base + m]     & 0x03030303u) << (2 * m));
            p1 |= ((s_fstep[base + m + 4] & 0x03030303u) << (2 * m));
        }
        if constexpr (F_BITS == 3) {
            uint32_t p2 = 0u;
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                p2 |= (((s_fstep[base + m] >> 2) & 0x01010101u) << m);
            }
            fine_out[(size_t) b * FW + (size_t) s * 3u + 0u] = p0;
            fine_out[(size_t) b * FW + (size_t) s * 3u + 1u] = p1;
            fine_out[(size_t) b * FW + (size_t) s * 3u + 2u] = p2;
        } else {
            fine_out[(size_t) b * FW + (size_t) s * 2u + 0u] = p0;
            fine_out[(size_t) b * FW + (size_t) s * 2u + 1u] = p1;
        }
    }

    // Reduce optimal weighted FP16 scale refit across all 128 steps
    for (int off = 64; off > 0; off >>= 1) {
        if (s < off) {
            s_num[s] += s_num[s + off];
            s_den[s] += s_den[s + off];
        }
        __syncthreads();
    }

    __shared__ float s_dfinal;
    if (s == 0) {
        float d_opt = d_sc;
        if (d_sc > 0.0f && s_den[0] > 1e-18 && s_num[0] > 0.0) {
            const float cand = (float) (s_num[0] / s_den[0]);
            const __half h = __float2half_rn(cand);
            const uint16_t hu = __half_as_ushort(h);
            if ((hu & 0x7C00u) != 0x7C00u && __half2float(h) > 0.0f) {
                d_opt = __half2float(h);
                d_refit_u16[b] = hu;
            } else {
                d_refit_u16[b] = __half_as_ushort(__float2half_rn(d_sc));
            }
        } else {
            d_refit_u16[b] = (d_sc > 0.0f) ? __half_as_ushort(__float2half_rn(d_sc)) : 0u;
        }
        s_dfinal = d_opt;
    }
    __syncthreads();

    if (E_out) {
        const float df = s_dfinal;
        float * erow = E_out + (size_t) b * (size_t) E_ld + (size_t) E_col0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            erow[4 * s + e] = wb[4 * s + e] - df * q_loc[e];
        }
    }
}

static __global__ void k_ait5v_merge_starts(
        const uint8_t * __restrict__ cand_syms,
        const float   * __restrict__ cand_cost,
        int B, bool first,
        uint8_t * __restrict__ best_syms,
        float   * __restrict__ best_cost) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const float c = cand_cost[b];
    if (first || c < best_cost[b]) {
        best_cost[b] = c;
        for (int i = 0; i < ENC_NSTEPS; ++i) {
            best_syms[(size_t) b * ENC_NSTEPS + i] = cand_syms[(size_t) b * ENC_NSTEPS + i];
        }
    }
}

template <int F_BITS>
static int aitv_cuda_encode_tensor_impl(
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms,
        int keep, int starts,
        const std::vector<std::vector<float>> * u512_panels) {
    if (!W_host || !dst_host || M <= 0 || K <= 0 || (M % AIT5V_SLAB_ROWS) != 0 || (K % AIT5V_BLOCK_K) != 0) {
        return -1;
    }
    constexpr int FW_WORDS = enc_fw_words<F_BITS>();
    constexpr int BLK_B    = enc_blk_bytes<F_BITS>();
    const size_t slab_b   = (size_t) (K / AIT5V_BLOCK_K) * (size_t) BLK_B;
    const int64_t n_slabs = M / AIT5V_SLAB_ROWS;
    if (dst_nbytes < (size_t) n_slabs * slab_b) {
        return -2;
    }
    if (keep <= 0) keep = 1024;
    if (keep > ENC_MAX_K) keep = ENC_MAX_K;
    if (starts <= 0) starts = 1;
    if (starts > 4) starts = 4;

    const auto t0 = std::chrono::steady_clock::now();

    std::vector<float> W_rot((size_t) M * (size_t) K);
    std::vector<float> pis_inv;
    if (pis_host) {
        pis_inv.resize((size_t) K);
        for (int64_t c = 0; c < K; ++c) pis_inv[(size_t) c] = (pis_host[c] != 0.0f) ? (1.0f / pis_host[c]) : 1.0f;
    }
    ai4_v3_rotate_matrix_cpu(W_host, W_rot.data(), M, K, 256, pis_host ? pis_inv.data() : nullptr);

    const bool do_ldlq = (plan != nullptr && !plan->is_diag_only && !plan->U_rot.empty() && plan->K == K && opts.use_ldlq);
    const bool gpu_ldlq_resident = do_ldlq && ((uint64_t) M * (uint64_t) K <= 250000000ULL);
    std::vector<float> E_all((do_ldlq && !gpu_ldlq_resident) ? (size_t) M * (size_t) K : 0u, 0.0f);
    std::vector<float> W_blk((size_t) M * (size_t) AIT5V_BLOCK_K);

    // Full-wave GPU chunk (164 rows for keep=1024, 328 for keep<=512 => 100% 3090 SM fill, ~460 MiB VRAM!)
    const int64_t wave_cap = (keep <= 512) ? 328 : 164;
    const int chunk_max = (int) std::min<int64_t>(M, wave_cap);
    const size_t max_tr = (size_t) keep * 256u;

    float    * d_Y      = nullptr;
    float    * d_W_raw  = nullptr;
    float    * d_col_w  = nullptr;
    float    * d_sc     = nullptr;
    float    * d_E      = nullptr;
    float    * d_Upanel = nullptr;
    size_t     d_Upanel_cap = 0;
    uint32_t * d_gcost  = nullptr;
    uint32_t * d_gtag   = nullptr;
    uint32_t * d_hs     = nullptr;
    uint16_t * d_hp     = nullptr;
    uint32_t * d_midg   = nullptr;
    uint8_t  * d_syms   = nullptr;
    uint8_t  * d_bsyms  = nullptr;
    float    * d_cost   = nullptr;
    float    * d_bcost  = nullptr;
    uint16_t * d_drefit = nullptr;
    uint32_t * d_cw     = nullptr;
    uint32_t * d_fw     = nullptr;

    auto cleanup = [&]() {
        if (d_Y)      cudaFree(d_Y);
        if (d_W_raw)  cudaFree(d_W_raw);
        if (d_col_w)  cudaFree(d_col_w);
        if (d_sc)     cudaFree(d_sc);
        if (d_E)      cudaFree(d_E);
        if (d_Upanel) cudaFree(d_Upanel);
        if (d_gcost)  cudaFree(d_gcost);
        if (d_gtag)   cudaFree(d_gtag);
        if (d_hs)     cudaFree(d_hs);
        if (d_hp)     cudaFree(d_hp);
        if (d_midg)   cudaFree(d_midg);
        if (d_syms)   cudaFree(d_syms);
        if (d_bsyms)  cudaFree(d_bsyms);
        if (d_cost)   cudaFree(d_cost);
        if (d_bcost)  cudaFree(d_bcost);
        if (d_drefit) cudaFree(d_drefit);
        if (d_cw)     cudaFree(d_cw);
        if (d_fw)     cudaFree(d_fw);
    };

    const size_t e_bytes = gpu_ldlq_resident
        ? ((size_t) M * (size_t) K * sizeof(float))
        : (do_ldlq ? ((size_t) chunk_max * AIT5V_BLOCK_K * sizeof(float)) : 0u);

    if (cudaMalloc(&d_Y,      (size_t) chunk_max * AIT5V_BLOCK_K * sizeof(float)) != cudaSuccess ||
        (do_ldlq && cudaMalloc(&d_W_raw, (size_t) chunk_max * AIT5V_BLOCK_K * sizeof(float)) != cudaSuccess) ||
        cudaMalloc(&d_col_w,  AIT5V_BLOCK_K * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_sc,     (size_t) chunk_max * sizeof(float)) != cudaSuccess ||
        (e_bytes > 0 && cudaMalloc(&d_E, e_bytes) != cudaSuccess) ||
        cudaMalloc(&d_gcost,  (size_t) chunk_max * max_tr * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_gtag,   (size_t) chunk_max * max_tr * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_hs,     (size_t) chunk_max * ENC_NSTEPS * (size_t) keep * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_hp,     (size_t) chunk_max * ENC_NSTEPS * (size_t) keep * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(&d_midg,   (size_t) chunk_max * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_syms,   (size_t) chunk_max * ENC_NSTEPS) != cudaSuccess ||
        cudaMalloc(&d_bsyms,  (size_t) chunk_max * ENC_NSTEPS) != cudaSuccess ||
        cudaMalloc(&d_cost,   (size_t) chunk_max * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_bcost,  (size_t) chunk_max * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_drefit, (size_t) chunk_max * sizeof(uint16_t)) != cudaSuccess ||
        cudaMalloc(&d_cw,     (size_t) chunk_max * AIT5V_COARSE_ROW_WORDS * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_fw,     (size_t) chunk_max * FW_WORDS * sizeof(uint32_t)) != cudaSuccess) {
        cleanup();
        return -3;
    }

    std::vector<uint16_t> h_drefit((size_t) chunk_max);
    std::vector<uint32_t> h_cw((size_t) chunk_max * AIT5V_COARSE_ROW_WORDS);
    std::vector<uint32_t> h_fw((size_t) chunk_max * FW_WORDS);
    std::vector<float>    h_E((do_ldlq && !gpu_ldlq_resident) ? (size_t) chunk_max * AIT5V_BLOCK_K : 0u);
    std::vector<float>    Y_host_fb((do_ldlq && !gpu_ldlq_resident) ? (size_t) M * AIT5V_BLOCK_K : 0u);
    std::vector<float>    U_panel;

    std::memset(dst_host, 0, (size_t) n_slabs * slab_b);
    const int64_t n_blk = K / AIT5V_BLOCK_K;

    for (int64_t bi = 0; bi < n_blk; ++bi) {
        for (int64_t r = 0; r < M; ++r) {
            std::memcpy(W_blk.data() + (size_t) r * AIT5V_BLOCK_K,
                        W_rot.data() + (size_t) r * (size_t) K + (size_t) bi * AIT5V_BLOCK_K,
                        AIT5V_BLOCK_K * sizeof(float));
        }

        float h_col_w[AIT5V_BLOCK_K];
        const bool use_col_w = (plan != nullptr && opts.hess_scale) && ait5v_compute_block_col_weights(plan, bi, h_col_w);
        if (use_col_w) {
            if (cudaMemcpy(d_col_w, h_col_w, AIT5V_BLOCK_K * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                cleanup();
                return -4;
            }
        }
        const float * col_w_dev = use_col_w ? d_col_w : nullptr;

        if (do_ldlq && bi > 0) {
            if (gpu_ldlq_resident) {
                const std::vector<float> * up = (u512_panels && (int64_t) u512_panels->size() > bi &&
                                                 (int64_t) (*u512_panels)[(size_t) bi].size() == bi * AIT5V_BLOCK_K * AIT5V_BLOCK_K)
                    ? &(*u512_panels)[(size_t) bi] : nullptr;
                if (up || ait5v_build_u512_panel(plan, bi, K, U_panel)) {
                    const std::vector<float> & U_src = up ? *up : U_panel;
                    const size_t need_u = U_src.size() * sizeof(float);
                    if (need_u > d_Upanel_cap) {
                        if (d_Upanel) cudaFree(d_Upanel);
                        d_Upanel = nullptr;
                        if (cudaMalloc(&d_Upanel, need_u) != cudaSuccess) {
                            cleanup();
                            return -3;
                        }
                        d_Upanel_cap = need_u;
                    }
                    if (cudaMemcpy(d_Upanel, U_src.data(), need_u, cudaMemcpyHostToDevice) != cudaSuccess) {
                        cleanup();
                        return -4;
                    }
                }
            } else {
                std::memcpy(Y_host_fb.data(), W_blk.data(), W_blk.size() * sizeof(float));
                const std::vector<float> * up = (u512_panels && (int64_t) u512_panels->size() > bi) ? &(*u512_panels)[(size_t) bi] : nullptr;
                ait5v_apply_ldlq_feedback_cpu(plan, bi, M, K, E_all.data(), Y_host_fb.data(), up);
            }
        }

        for (int64_t r0 = 0; r0 < M; r0 += chunk_max) {
            const int bc = (int) std::min<int64_t>(chunk_max, M - r0);
            const float * src_y_host = (do_ldlq && bi > 0 && !gpu_ldlq_resident)
                ? (Y_host_fb.data() + (size_t) r0 * AIT5V_BLOCK_K)
                : (W_blk.data() + (size_t) r0 * AIT5V_BLOCK_K);
            if (cudaMemcpy(d_Y, src_y_host, (size_t) bc * AIT5V_BLOCK_K * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                cleanup();
                return -4;
            }
            if (do_ldlq) {
                if (cudaMemcpy(d_W_raw, W_blk.data() + (size_t) r0 * AIT5V_BLOCK_K,
                               (size_t) bc * AIT5V_BLOCK_K * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                    cleanup();
                    return -4;
                }
                if (bi > 0 && gpu_ldlq_resident && d_Upanel) {
                    const dim3 ggrid(AIT5V_BLOCK_K / 16, (bc + 15) / 16);
                    const dim3 gblk(16, 16);
                    k_ait5v_ldlq_accum<<<ggrid, gblk>>>(
                        d_E + (size_t) r0 * (size_t) K, d_Upanel, d_Y, bc, (int) (bi * AIT5V_BLOCK_K), K);
                }
            }

            k_aitv_init_scales<F_BITS><<<bc, 128>>>(d_Y, col_w_dev, bc, d_sc);

            for (int st = 0; st < starts; ++st) {
                const int roll0 = ((st * ENC_NSTEPS) / starts) & ~3;
                const int roll1 = (roll0 + ENC_NSTEPS / 2) & 127;

                // Pass 1: midpoint-rolled unconstrained
                k_aitv_enc_beam_pass<F_BITS><<<bc, ENC_NT>>>(
                    d_Y, col_w_dev, d_sc, nullptr, nullptr, bc, keep, roll1,
                    d_gcost, d_gtag, d_hs, d_hp, d_midg, nullptr, nullptr);

                // Pass 2: constrained start=end=mid_g
                k_aitv_enc_beam_pass<F_BITS><<<bc, ENC_NT>>>(
                    d_Y, col_w_dev, d_sc, d_midg, d_midg, bc, keep, roll0,
                    d_gcost, d_gtag, d_hs, d_hp, nullptr, d_syms, d_cost);

                if (starts == 1) {
                    std::swap(d_syms, d_bsyms);
                } else {
                    const int mg = (bc + 255) / 256;
                    k_ait5v_merge_starts<<<mg, 256>>>(d_syms, d_cost, bc, st == 0, d_bsyms, d_bcost);
                }
            }

            float * e_ptr = nullptr;
            int64_t e_ld  = AIT5V_BLOCK_K;
            int64_t e_c0  = 0;
            if (do_ldlq) {
                if (gpu_ldlq_resident) {
                    e_ptr = d_E + (size_t) r0 * (size_t) K;
                    e_ld  = K;
                    e_c0  = bi * AIT5V_BLOCK_K;
                } else {
                    e_ptr = d_E;
                }
            }

            k_aitv_pack_and_refit<F_BITS><<<bc, 128>>>(
                d_Y, do_ldlq ? d_W_raw : nullptr, col_w_dev, d_sc, d_bsyms, bc,
                d_drefit, d_cw, d_fw, e_ptr, e_ld, e_c0);

            if (cudaDeviceSynchronize() != cudaSuccess) {
                cleanup();
                return -5;
            }

            if (cudaMemcpy(h_drefit.data(), d_drefit, (size_t) bc * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(h_cw.data(), d_cw, (size_t) bc * AIT5V_COARSE_ROW_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
                cudaMemcpy(h_fw.data(), d_fw, (size_t) bc * FW_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess ||
                (do_ldlq && !gpu_ldlq_resident && cudaMemcpy(h_E.data(), d_E, (size_t) bc * AIT5V_BLOCK_K * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)) {
                cleanup();
                return -6;
            }

            for (int i = 0; i < bc; ++i) {
                const int64_t r    = r0 + i;
                const int64_t slab = r / AIT5V_SLAB_ROWS;
                const int64_t sr   = r % AIT5V_SLAB_ROWS;
                uint8_t * blk = dst_host + (size_t) slab * slab_b + (size_t) bi * BLK_B;
                reinterpret_cast<uint16_t *>(blk)[sr] = h_drefit[(size_t) i];
                std::memcpy(reinterpret_cast<uint32_t *>(blk + AIT5V_SCALE_BYTES) + (size_t) sr * AIT5V_COARSE_ROW_WORDS,
                            h_cw.data() + (size_t) i * AIT5V_COARSE_ROW_WORDS,
                            AIT5V_COARSE_ROW_WORDS * sizeof(uint32_t));
                std::memcpy(reinterpret_cast<uint32_t *>(blk + AIT5V_SCALE_BYTES + AIT5V_COARSE_BYTES) + (size_t) sr * FW_WORDS,
                            h_fw.data() + (size_t) i * FW_WORDS,
                            FW_WORDS * sizeof(uint32_t));
                if (do_ldlq && !gpu_ldlq_resident) {
                    std::memcpy(E_all.data() + (size_t) r * (size_t) K + (size_t) bi * AIT5V_BLOCK_K,
                                h_E.data() + (size_t) i * AIT5V_BLOCK_K,
                                AIT5V_BLOCK_K * sizeof(float));
                }
            }
        }
    }

    cleanup();
    if (elapsed_ms) {
        *elapsed_ms = (float) std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return 0;
}

} // namespace ait5v_enc_gpu

int ait5v_cuda_encode_tensor_ex(
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms,
        int keep, int starts,
        const std::vector<std::vector<float>> * u512_panels) {
    return ait5v_enc_gpu::aitv_cuda_encode_tensor_impl<3>(
        W_host, M, K, plan, pis_host, opts, dst_host, dst_nbytes, elapsed_ms, keep, starts, u512_panels);
}

int ait4v_cuda_encode_tensor_ex(
        const float * W_host, int64_t M, int64_t K,
        const ai4_v3_hess_plan * plan,
        const float * pis_host,
        const ai4_v3_encode_opts & opts,
        uint8_t * dst_host, size_t dst_nbytes,
        float * elapsed_ms,
        int keep, int starts) {
    return ait5v_enc_gpu::aitv_cuda_encode_tensor_impl<2>(
        W_host, M, K, plan, pis_host, opts, dst_host, dst_nbytes, elapsed_ms, keep, starts, nullptr);
}

#endif // GGML_USE_CUDA
