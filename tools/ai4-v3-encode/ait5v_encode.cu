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
#include <cuda_runtime.h>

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

static __device__ __forceinline__ void bitonic_sort_u64(uint64_t * keys, int n, uint32_t * tags = nullptr) {
    int p = 1;
    while (p < n) p <<= 1;
    const int tid = threadIdx.x;
    for (int i = n + tid; i < p; i += ENC_NT) {
        keys[i] = ~0ull;
        if (tags) tags[i] = 0;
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
                        if (tags) {
                            const uint32_t tmp = tags[i];
                            tags[i] = tags[ixj];
                            tags[ixj] = tmp;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
}

static __device__ __forceinline__ uint32_t transition_state(const uint32_t * suffix, uint32_t tag) {
    return (suffix[tag >> 8] << 8) | (tag & 255u);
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

    // Static shared memory stays below 48 KiB.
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
                const float df = __fmaf_rn(-qf, d_sc, xv);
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

        // 2. Partition Kcur parent slots into G equivalence classes by 16-bit suffix (s_bG[slot] & 0xFFFFu).
        //    Two transitions share a 24-bit suffix g iff their parents share h16 and use the same sym.
        //    Deduplicating within each h16 class guarantees every candidate has a unique 24-bit g, so
        //    Stage A/B/C selects the exact global top K_beam unique survivors on GPU with zero CPU replay.
        //    Reuse dead s_cand_u[0..Kcur-1] for sorted slot indices and s_cand_u[1024..1024+G-1] for (p0<<16)|cnt.
        for (int i = tid; i < Kcur; i += ENC_NT) {
            const uint32_t h16 = s_bG[i] & 0xFFFFu;
            s_keys[i] = ((uint64_t) h16 << 16) | (uint64_t) i;
        }
        __syncthreads();
        bitonic_sort_u64(s_keys, Kcur);

        uint64_t head_key[ENC_MAX_K / ENC_NT];
        for (int it = 0, i = tid; i < Kcur; ++it, i += ENC_NT) {
            const uint64_t ki   = s_keys[i];
            const uint32_t h16  = (uint32_t) (ki >> 16);
            const uint32_t slot = (uint32_t) (ki & 0xFFFFu);
            s_cand_u[i] = slot;
            const bool is_head = (i == 0) || ((uint32_t) (s_keys[i - 1] >> 16) != h16);
            if (is_head) {
                int j = i + 1;
                while (j < Kcur && (uint32_t) (s_keys[j] >> 16) == h16) ++j;
                s_cand_tag[i] = ((uint32_t) i << 16) | (uint32_t) (j - i);
                head_key[it]  = (uint64_t) slot; // min slot in class => classes sorted by ascending min s_bM
            } else {
                s_cand_tag[i] = 0u;
                head_key[it]  = ~0ull;
            }
        }
        __syncthreads();
        for (int it = 0, i = tid; i < Kcur; ++it, i += ENC_NT) {
            s_keys[i] = head_key[it];
        }
        __syncthreads();
        bitonic_sort_u64(s_keys, Kcur, s_cand_tag);

        if (tid == 0) s_meta[10] = 0u;
        __syncthreads();
        for (int i = tid; i < Kcur; i += ENC_NT) {
            if (s_keys[i] != ~0ull) {
                s_cand_u[1024 + i] = s_cand_tag[i];
                atomicMax(&s_meta[10], (uint32_t) (i + 1));
            }
        }
        __syncthreads();
        const int G = (int) s_meta[10];
        const int N_uniq = G * ns;
        const int Klive  = (N_uniq < K_beam) ? N_uniq : K_beam;

        // 3. Select exact top Klive unique-g transitions (ordered by (cost_bits, state)) into s_keys/s_cand_tag.
        if (N_uniq <= K_beam) {
            for (int i = tid; i < N_uniq; i += ENC_NT) {
                const int c = i >> ns_bits;
                const uint32_t si  = (uint32_t) (i & (ns - 1));
                const uint32_t sym = (si << c_bits) | forced_low;
                const uint32_t rng = s_cand_u[1024 + c];
                const int p0 = (int) (rng >> 16);
                const int pn = p0 + (int) (rng & 0xFFFFu);
                uint64_t best_key = ~0ull;
                uint32_t best_tag = 0u;
                for (int p = p0; p < pn; ++p) {
                    const int slot = (int) s_cand_u[p];
                    const uint32_t s  = (s_bG[slot] << 8) | sym;
                    const uint32_t cw = dev_coarse_ih4(s, ph);
                    const float step_e = s_tab[0][ cw        & 0xFFu]
                                       + s_tab[1][(cw >>  8) & 0xFFu]
                                       + s_tab[2][(cw >> 16) & 0xFFu]
                                       + s_tab[3][(cw >> 24) & 0xFFu];
                    const uint32_t u = __float_as_uint(s_bM[slot] + step_e);
                    const uint64_t key = ((uint64_t) u << 32) | (uint64_t) s;
                    if (key < best_key) {
                        best_key = key;
                        best_tag = ((uint32_t) slot << 8) | sym;
                    }
                }
                s_keys[i]     = best_key;
                s_cand_tag[i] = best_tag;
            }
            __syncthreads();
            bitonic_sort_u64(s_keys, N_uniq, s_cand_tag);
        } else {
            // Stage A: Evaluate best S0 classes (K_beam <= N0 = S0 * ns <= 2048) in SMEM to get exact bound
            const int S0_cap = ENC_MAX_CAND >> ns_bits;
            const int S0 = (G < S0_cap) ? G : S0_cap;
            const int N0 = S0 * ns;
            for (int i = tid; i < N0; i += ENC_NT) {
                const int c = i >> ns_bits;
                const uint32_t si  = (uint32_t) (i & (ns - 1));
                const uint32_t sym = (si << c_bits) | forced_low;
                const uint32_t rng = s_cand_u[1024 + c];
                const int p0 = (int) (rng >> 16);
                const int pn = p0 + (int) (rng & 0xFFFFu);
                uint64_t best_key = ~0ull;
                uint32_t best_tag = 0u;
                for (int p = p0; p < pn; ++p) {
                    const int slot = (int) s_cand_u[p];
                    const uint32_t s  = (s_bG[slot] << 8) | sym;
                    const uint32_t cw = dev_coarse_ih4(s, ph);
                    const float step_e = s_tab[0][ cw        & 0xFFu]
                                       + s_tab[1][(cw >>  8) & 0xFFu]
                                       + s_tab[2][(cw >> 16) & 0xFFu]
                                       + s_tab[3][(cw >> 24) & 0xFFu];
                    const uint32_t u = __float_as_uint(s_bM[slot] + step_e);
                    const uint64_t key = ((uint64_t) u << 32) | (uint64_t) s;
                    if (key < best_key) {
                        best_key = key;
                        best_tag = ((uint32_t) slot << 8) | sym;
                    }
                }
                s_keys[i]     = best_key;
                s_cand_tag[i] = best_tag;
            }
            __syncthreads();
            bitonic_sort_u64(s_keys, N0, s_cand_tag);

            if (S0 < G) {
                const uint64_t bound   = s_keys[K_beam - 1];
                const uint32_t u_bound = (uint32_t) (bound >> 32);
                const float    f_bound = __uint_as_float(u_bound);
                uint32_t l_min = (uint32_t) (s_keys[0] >> 32);
                for (int k = tid; k < K_beam; k += ENC_NT) {
                    g_cost[k] = (uint32_t) (s_keys[k] >> 32);
                    g_tag[k]  = s_cand_tag[k];
                }
                if (tid == 0) s_meta[7] = (uint32_t) K_beam;
                __syncthreads();

                // Stage B: Stream remaining classes S0..G-1 with early exit & warp-aggregated filtering
                const int lane = tid & 31;
                const unsigned lane_lt_mask = (1u << lane) - 1u;
                const float min_e_safe = min_e * 0.999999f;
                if (ns == ENC_NT) {
                    const uint32_t sym = (uint32_t) tid;
                    for (int c = S0; c < G; ++c) {
                        const uint32_t rng = s_cand_u[1024 + c];
                        const int p0 = (int) (rng >> 16);
                        const int pn = p0 + (int) (rng & 0xFFFFu);
                        if (s_bM[s_cand_u[p0]] + min_e_safe > f_bound) break;
                        uint64_t best_key = ~0ull;
                        uint32_t best_tag = 0u;
                        for (int p = p0; p < pn; ++p) {
                            const int slot = (int) s_cand_u[p];
                            const float bm = s_bM[slot];
                            if (bm + min_e_safe > f_bound) break;
                            const uint32_t s  = (s_bG[slot] << 8) | sym;
                            const uint32_t cw = dev_coarse_ih4(s, ph);
                            const float step_e = s_tab[0][ cw        & 0xFFu]
                                               + s_tab[1][(cw >>  8) & 0xFFu]
                                               + s_tab[2][(cw >> 16) & 0xFFu]
                                               + s_tab[3][(cw >> 24) & 0xFFu];
                            const uint32_t u = __float_as_uint(bm + step_e);
                            const uint64_t key = ((uint64_t) u << 32) | (uint64_t) s;
                            if (key < best_key) {
                                best_key = key;
                                best_tag = ((uint32_t) slot << 8) | sym;
                            }
                        }
                        const bool keep = (best_key < bound);
                        const unsigned mask = __ballot_sync(0xFFFFFFFFu, keep);
                        if (mask) {
                            const uint32_t u = (uint32_t) (best_key >> 32);
                            if (keep && u < l_min) l_min = u;
                            uint32_t base = 0u;
                            if (lane == 0) base = atomicAdd(&s_meta[7], (uint32_t) __popc(mask));
                            base = __shfl_sync(0xFFFFFFFFu, base, 0);
                            if (keep) {
                                const uint32_t pos = base + (uint32_t) __popc(mask & lane_lt_mask);
                                g_cost[pos] = u;
                                g_tag[pos]  = best_tag;
                            }
                        }
                    }
                } else {
                    for (int i = N0 + tid; i < N_uniq; i += ENC_NT) {
                        const int c = i >> ns_bits;
                        const uint32_t si  = (uint32_t) (i & (ns - 1));
                        const uint32_t sym = (si << c_bits) | forced_low;
                        const uint32_t rng = s_cand_u[1024 + c];
                        const int p0 = (int) (rng >> 16);
                        const int pn = p0 + (int) (rng & 0xFFFFu);
                        if (s_bM[s_cand_u[p0]] + min_e_safe > f_bound) continue;
                        uint64_t best_key = ~0ull;
                        uint32_t best_tag = 0u;
                        for (int p = p0; p < pn; ++p) {
                            const int slot = (int) s_cand_u[p];
                            const float bm = s_bM[slot];
                            if (bm + min_e_safe > f_bound) break;
                            const uint32_t s  = (s_bG[slot] << 8) | sym;
                            const uint32_t cw = dev_coarse_ih4(s, ph);
                            const float step_e = s_tab[0][ cw        & 0xFFu]
                                               + s_tab[1][(cw >>  8) & 0xFFu]
                                               + s_tab[2][(cw >> 16) & 0xFFu]
                                               + s_tab[3][(cw >> 24) & 0xFFu];
                            const uint32_t u = __float_as_uint(bm + step_e);
                            const uint64_t key = ((uint64_t) u << 32) | (uint64_t) s;
                            if (key < best_key) {
                                best_key = key;
                                best_tag = ((uint32_t) slot << 8) | sym;
                            }
                        }
                        if (best_key < bound) {
                            const uint32_t u = (uint32_t) (best_key >> 32);
                            if (u < l_min) l_min = u;
                            const uint32_t pos = atomicAdd(&s_meta[7], 1u);
                            g_cost[pos] = u;
                            g_tag[pos]  = best_tag;
                        }
                    }
                }
                __syncthreads();

                // Stage C: Select exact top K_beam from the compact filtered unique-g buffer
                const int n_filt = (int) s_meta[7];
                if (n_filt <= K_beam) {
                    // Stage A winners in s_keys[0..K_beam-1] / s_cand_tag[0..K_beam-1] are already exact & sorted.
                } else if (n_filt <= ENC_MAX_CAND) {
                    for (int i = tid; i < n_filt; i += ENC_NT) {
                        s_keys[i]     = ((uint64_t) g_cost[i] << 32) | transition_state(s_bG, g_tag[i]);
                        s_cand_tag[i] = g_tag[i];
                    }
                    __syncthreads();
                    bitonic_sort_u64(s_keys, n_filt, s_cand_tag);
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
                        s_meta[6] = (uint32_t) K_beam; // need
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
                    // Only the threshold bucket can straddle the cut. Select its lowest states exactly,
                    // independent of the order in which warps reserved slots in the compact buffer.
                    const uint32_t u_th = s_meta[3];
                    __syncthreads();
                    if (tid == 0) {
                        s_meta[3] = 0u;
                        s_meta[7] = 0u;
                        s_meta[9] = 0u;
                    }
                    __syncthreads();
                    for (int i = tid; i < n_filt; i += ENC_NT) {
                        if (g_cost[i] == u_th) atomicAdd(&s_meta[9], 1u);
                    }
                    __syncthreads();
                    const bool split_tie = s_meta[9] > s_meta[6];
                    __syncthreads();
                    if (split_tie) {
                        for (int sh = 24; sh >= 0; sh -= 8) {
                            s_hist[tid] = 0u;
                            const uint32_t prefix = s_meta[3];
                            __syncthreads();
                            for (int i = tid; i < n_filt; i += ENC_NT) {
                                if (g_cost[i] != u_th) continue;
                                const uint32_t bin = (transition_state(s_bG, g_tag[i]) - prefix) >> sh;
                                if (bin < 256u) atomicAdd(&s_hist[bin], 1u);
                            }
                            __syncthreads();
                            if (tid == 0) {
                                uint32_t need = s_meta[6];
                                for (int j = 0; j < 256; ++j) {
                                    if (s_hist[j] >= need) {
                                        s_meta[3] = prefix | ((uint32_t) j << sh);
                                        s_meta[6] = need;
                                        break;
                                    }
                                    need -= s_hist[j];
                                }
                            }
                            __syncthreads();
                        }
                    }
                    const uint32_t last = split_tie ? s_meta[3] : 0xFFFFFFFFu;
                    for (int i = tid; i < n_filt; i += ENC_NT) {
                        const uint32_t u = g_cost[i];
                        if (u < u_th || (u == u_th && transition_state(s_bG, g_tag[i]) <= last)) {
                            const uint32_t pos = atomicAdd(&s_meta[7], 1u);
                            if (pos < (uint32_t) K_beam) {
                                s_cand_u[pos]   = u;
                                s_cand_tag[pos] = g_tag[i];
                            }
                        }
                    }
                    __syncthreads();
                    for (int k = tid; k < K_beam; k += ENC_NT) {
                        s_keys[k] = ((uint64_t) s_cand_u[k] << 32) | transition_state(s_bG, s_cand_tag[k]);
                    }
                    __syncthreads();
                    bitonic_sort_u64(s_keys, K_beam, s_cand_tag);
                }
            }
        }

        // 4. Stage next (g, u) into dead s_cand_u[0..1023] / s_cand_u[1024..2047] before overwriting s_bG/s_bM
        //    to avoid any in-place read-after-write race on s_bG[slot].
        for (int k = tid; k < Klive; k += ENC_NT) {
            const uint64_t kv   = s_keys[k];
            const uint32_t u    = (uint32_t) (kv >> 32);
            const uint32_t tag  = s_cand_tag[k];
            const uint32_t slot = tag >> 8;
            const uint32_t sym  = tag & 0xFFu;
            const uint32_t s    = (s_bG[slot] << 8) | sym;
            s_cand_u[k]         = s & 0x00FFFFFFu;
            s_cand_u[1024 + k]  = u;
            hist_s[(size_t) t * (size_t) K_beam + (size_t) k] = s;
            hist_p[(size_t) t * (size_t) K_beam + (size_t) k] = (uint16_t) slot;
        }
        __syncthreads();
        for (int k = tid; k < Klive; k += ENC_NT) {
            s_bG[k] = s_cand_u[k];
            s_bM[k] = __uint_as_float(s_cand_u[1024 + k]);
        }
        if (tid == 0) {
            s_meta[0] = (uint32_t) Klive;
        }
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
    if (plan && (plan->K != K || plan->rb != 256 || plan->blk_w != 128 || (!plan->is_diag_only && plan->U_rot.size() != (size_t) K * K))) return -1;

    const auto t0 = std::chrono::steady_clock::now();

    std::vector<float> W_rot((size_t) M * (size_t) K);
    std::vector<float> pis_inv;
    if (pis_host) {
        pis_inv.resize((size_t) K);
        for (int64_t c = 0; c < K; ++c) pis_inv[(size_t) c] = (pis_host[c] != 0.0f) ? (1.0f / pis_host[c]) : 1.0f;
    }
    ai4_v3_rotate_matrix_cpu(W_host, W_rot.data(), M, K, 256, pis_host ? pis_inv.data() : nullptr);

    for (float v : W_rot) if (!std::isfinite(v)) return -1;
    const bool do_ldlq = (plan != nullptr && !plan->is_diag_only && !plan->U_rot.empty() && plan->K == K && opts.use_ldlq);
    const bool gpu_ldlq_resident = do_ldlq && ((uint64_t) M * (uint64_t) K <= 250000000ULL);
    std::vector<float> E_all((do_ldlq && !gpu_ldlq_resident) ? (size_t) M * (size_t) K : 0u, 0.0f);
    std::vector<float> W_blk((size_t) M * (size_t) AIT5V_BLOCK_K);

    // Full-wave GPU chunk (164 rows for keep=1024, 328 for keep<=512 => 100% 3090 SM fill, ~460 MiB VRAM!)
    const int64_t wave_cap = (keep <= 512) ? 328 : 164;
    const int chunk_max = (int) std::min<int64_t>(M, wave_cap);
    const size_t max_tr = (size_t) keep * 256u;

    float    * d_Y      = nullptr;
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

    auto cleanup = [&]() {
        if (d_Y)      cudaFree(d_Y);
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
    };

    const size_t e_bytes = gpu_ldlq_resident ? (size_t) M * K * sizeof(float) : 0u;
    if (cudaMalloc(&d_Y,      (size_t) chunk_max * AIT5V_BLOCK_K * sizeof(float)) != cudaSuccess ||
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
        cudaMalloc(&d_bcost, (size_t) chunk_max * sizeof(float)) != cudaSuccess) {
        cleanup();
        return -3;
    }

    std::vector<uint32_t> coarse((size_t) chunk_max * AIT5V_COARSE_ROW_WORDS);
    std::vector<float> scales(chunk_max);
    std::vector<float> targets((size_t) chunk_max * AIT5V_BLOCK_K);
    std::vector<float> errors(gpu_ldlq_resident ? targets.size() : 0u);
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
        const bool use_col_w = plan && opts.hess_scale;
        if (use_col_w && !ait5v_compute_block_col_weights(plan, bi, h_col_w)) {
            cleanup();
            return -1;
        }
        const double * metric = use_col_w ? plan->S_512.data() + bi * AIT5V_BLOCK_K * AIT5V_BLOCK_K : nullptr;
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
                if (!up && !ait5v_build_u512_panel(plan, bi, K, U_panel)) {
                    cleanup();
                    return -1;
                } else {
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
            if (bi > 0 && gpu_ldlq_resident) {
                const dim3 ggrid(AIT5V_BLOCK_K / 16, (bc + 15) / 16);
                const dim3 gblk(16, 16);
                ait5v_enc_gpu::k_ait5v_ldlq_accum<<<ggrid, gblk>>>(
                    d_E + (size_t) r0 * (size_t) K, d_Upanel, d_Y, bc, (int) (bi * AIT5V_BLOCK_K), K);
                if (cudaMemcpy(targets.data(), d_Y, (size_t) bc * AIT5V_BLOCK_K * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                    cleanup();
                    return -4;
                }
                src_y_host = targets.data();
            }
            for (int i = 0; i < bc; ++i) {
                scales[i] = ait5v_initial_scale(src_y_host + i * AIT5V_BLOCK_K, use_col_w ? h_col_w : nullptr, enc_def_unit<F_BITS>());
                if (scales[i] < 0.0f) {
                    cleanup();
                    return -1;
                }
            }
            if (cudaMemcpy(d_sc, scales.data(), bc * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                cleanup();
                return -4;
            }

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

            if (cudaGetLastError() != cudaSuccess ||
                cudaMemcpy(coarse.data(), d_bsyms, (size_t) bc * AIT5V_STEPS_PER_BLOCK, cudaMemcpyDeviceToHost) != cudaSuccess) {
                cleanup();
                return -5;
            }

            const bool do_sink = (opts.dead_col_mask != nullptr && opts.sink_cap > 0.0f && opts.sink_n_obs >= opts.sink_min_obs);
            const float * row_w_gpu = (opts.row_w && opts.row_w_len >= M) ? opts.row_w : nullptr;
            uint64_t local_sink_cols = 0u;
            int failed = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(|:failed) reduction(+:local_sink_cols)
#endif
            for (int i = 0; i < bc; ++i) {
                const int64_t r = r0 + i;
                const int sr = r % AIT5V_SLAB_ROWS;
                uint8_t * blk = dst_host + (size_t) (r / AIT5V_SLAB_ROWS) * slab_b + (size_t) bi * BLK_B;
                uint16_t * dh = reinterpret_cast<uint16_t *>(blk);
                uint32_t * cw = reinterpret_cast<uint32_t *>(blk + AIT5V_SCALE_BYTES) + (size_t) sr * AIT5V_COARSE_ROW_WORDS;
                uint32_t * fw = reinterpret_cast<uint32_t *>(blk + AIT5V_SCALE_BYTES + AIT5V_COARSE_BYTES) + (size_t) sr * FW_WORDS;
                const float * y = src_y_host + (size_t) i * AIT5V_BLOCK_K;
                std::memcpy(cw, coarse.data() + (size_t) i * AIT5V_COARSE_ROW_WORDS, AIT5V_STEPS_PER_BLOCK);
                float * error = nullptr;
                if (do_ldlq && bi + 1 < n_blk) {
                    error = gpu_ldlq_resident ? errors.data() + (size_t) i * AIT5V_BLOCK_K : E_all.data() + (size_t) r * K + (size_t) bi * AIT5V_BLOCK_K;
                }
                const bool dead_row = (row_w_gpu != nullptr && row_w_gpu[(size_t) r] >= 0.0f && row_w_gpu[(size_t) r] <= opts.dead_row_eps);
                const float * y_fit = y;
                float y_sink_buf[AIT5V_BLOCK_K];
                if (do_sink && scales[i] > 0.0f && !dead_row) {
                    const uint8_t * dc_blk = opts.dead_col_mask + (size_t) bi * AIT5V_BLOCK_K;
                    bool any_dead = false;
                    for (int c = 0; c < AIT5V_BLOCK_K; ++c) {
                        if (dc_blk[c]) { any_dead = true; break; }
                    }
                    if (any_dead) {
                        double e2 = 0.0;
                        for (int c = 0; c < AIT5V_BLOCK_K; ++c) e2 += (double) y[c] * (double) y[c];
                        const float abs_cap = opts.sink_cap * (float) std::sqrt(e2 / (double) AIT5V_BLOCK_K);
                        if (abs_cap > 0.0f && std::isfinite(abs_cap)) {
                            std::memcpy(y_sink_buf, y, sizeof(y_sink_buf));
                            uint16_t tmp_dh = 0u;
                            const int n_fine = (F_BITS == 2) ? 4 : 8;
                            const int step_delta = (F_BITS == 2) ? AIT4V_DELTA : AIT5V_DELTA;
                            const int centre_i = (F_BITS == 2) ? (int) AIT4V_CENTRE : (int) AIT5V_CENTRE;
                            for (int sit = 0; sit < 2; ++sit) {
                                if (!ait5v_finish_row(y_sink_buf, metric, scales[i], cw, fw, tmp_dh, W_blk.data() + (size_t) r * AIT5V_BLOCK_K, nullptr, F_BITS)) {
                                    failed = 1;
                                    break;
                                }
                                const float sc_cur = ai4_fp16_to_fp32(tmp_dh);
                                float q_cur[AIT5V_BLOCK_K];
                                for (int s = 0; s < AIT5V_STEPS_PER_BLOCK; ++s) {
                                    const uint32_t cword = ait5v_coarse_u32(ait5v_get_state(cw, s), s & 3);
                                    for (int e = 0; e < 4; ++e) {
                                        const int idx = 4 * s + e;
                                        const int base = AIT5V_SC * (int) ((cword >> (8 * e)) & 255) - centre_i;
                                        int best_j = 0;
                                        double best_d = INFINITY;
                                        for (int j = 0; j < n_fine; ++j) {
                                            const double d = (double) y_sink_buf[idx] - (double) (base + j * step_delta) * (double) sc_cur;
                                            if (d * d < best_d) { best_d = d * d; best_j = j; }
                                        }
                                        q_cur[idx] = (float) (base + best_j * step_delta) * sc_cur;
                                    }
                                }
                                for (int sub = 0; sub < 2; ++sub) {
                                    ai4_v3_nullspace_sink_step_cpu(
                                        y + sub * 256, q_cur + sub * 256, 256,
                                        dc_blk + sub * 256, abs_cap, y_sink_buf + sub * 256, nullptr);
                                }
                            }
                            if (!failed) {
                                y_fit = y_sink_buf;
                                for (int c = 0; c < AIT5V_BLOCK_K; ++c) {
                                    if (dc_blk[c]) ++local_sink_cols;
                                }
                            }
                        }
                    }
                }
                if (!failed && !ait5v_finish_row(y_fit, metric, scales[i], cw, fw, dh[sr], W_blk.data() + (size_t) r * AIT5V_BLOCK_K, error, F_BITS)) failed = 1;
            }
            if (opts.sink_count_out) *opts.sink_count_out += local_sink_cols;
            if (failed) {
                cleanup();
                return -1;
            }
            if (gpu_ldlq_resident && bi + 1 < n_blk &&
                cudaMemcpy2D(d_E + (size_t) r0 * K + (size_t) bi * AIT5V_BLOCK_K, (size_t) K * sizeof(float), errors.data(),
                             AIT5V_BLOCK_K * sizeof(float), AIT5V_BLOCK_K * sizeof(float), bc, cudaMemcpyHostToDevice) != cudaSuccess) {
                cleanup();
                return -6;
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
        int keep, int starts,
        const std::vector<std::vector<float>> * u512_panels) {
    return ait5v_enc_gpu::aitv_cuda_encode_tensor_impl<2>(
        W_host, M, K, plan, pis_host, opts, dst_host, dst_nbytes, elapsed_ms, keep, starts, u512_panels);
}

#endif // GGML_USE_CUDA
