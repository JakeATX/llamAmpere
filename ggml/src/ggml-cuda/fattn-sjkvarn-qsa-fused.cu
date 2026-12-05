// [Q4_SJQSA_FUSED] Fused sparse QSA SJ-KVaRN 4/4 Split-K decode/verify Flash Attention (sm_86+, D=256, T=1..8).
// Switch: GGML_CUDA_Q4_SJQSA_FUSED=1 (default OFF).

#include "fattn-sjkvarn-qsa-fused.cuh"
#include "fattn-common.cuh"
#include "fattn-sjkvarn-rot.cuh"
#include "mma.cuh"
#include "qsa-resident.cuh"
#include "qsa-resident-clock.cuh"
#include "../ggml-sjkvarn.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cstdint>
#include <cstdlib>
#include <cstring>

bool ggml_cuda_q4_sjqsa_fused_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_CUDA_Q4_SJQSA_FUSED");
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0 &&
               std::strcmp(e, "off") != 0 && std::strcmp(e, "false") != 0 && std::strcmp(e, "no") != 0;
    }();
    return on;
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_q4_sjqsa_fused_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED_VARS(device, dst);
    return false;
}

size_t ggml_cuda_q4_sjqsa_fused_alloc_size(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);
    return ggml_nbytes(dst);
}

bool ggml_cuda_q4_sjqsa_fused_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, dst);
    return false;
}

#else // NVIDIA CUDA

namespace {

using namespace ggml_cuda_mma;

constexpr int SJQ_D           = 256;
constexpr int SJQ_D2          = SJQ_D / 2;   // 128 half2s
constexpr int SJQ_NBATCH      = 32;          // 2 strips x 16 rows = 8 QSA 4-token pools
constexpr int SJQ_NCOLS2      = 8;           // GQA head columns per MMA B tile
constexpr int SJQ_STRIDE_KV   = SJQ_D2;      // 128 half2s (conflict-free XOR-swizzled ldmatrix)
constexpr int SJQ_STRIDE_Q    = SJQ_D2 + 4;  // 132 half2s
constexpr int SJQ_COMB_STRIDE = SJQ_D + 4;   // 260 floats

static __device__ __forceinline__ uint32_t sjq_lop3_and_or(const uint32_t x, const uint32_t mask, const uint32_t magic) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(x), "r"(mask), "r"(magic));
    return r;
}

static __device__ __forceinline__ half2 sjq_u32_to_h2(const uint32_t u) {
    half2 h;
    memcpy(&h, &u, sizeof(h));
    return h;
}

static __device__ __forceinline__ uint32_t sjq_h2_to_u32(const half2 h) {
    uint32_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

static __device__ __forceinline__ void sjq_store_swz_h2(half2 * __restrict__ tile, const int row, const int pair, const half2 val) {
    *(half2 *) ((char *) tile + swizzle_bytes<true, half2>(row, pair, SJQ_STRIDE_KV)) = val;
}

// Extract a single 4-bit code pair (d, d+1) from a fragment-order K payload (general fallback path).
static __device__ __forceinline__ half2 sjq_decode_k_pair_general(
        const char * __restrict__ rec, const fattn_sj_kvarn_ctx & kv, const int token, const int pair) {
    const int d  = 2 * pair;
    const int s  = token >> 4;
    const int tt = token & 15;
    const int c  = d >> 4;
    const int dd = d & 15;
    const int lane_f = 4 * (tt & 7) + ((dd >> 1) & 3);
    const int l      = (tt >> 3) + 2 * (dd >> 3); // 0..3; e=0 at nibble l, e=1 at nibble l+4
    const uint32_t word = __ldg((const uint32_t *) rec + (s * 16 + c) * 32 + lane_f);
    const uint32_t raw  = sjq_lop3_and_or(word >> (4 * l), 0x000F000FU, 0x64006400U);
    const half2 code    = __hsub2(sjq_u32_to_h2(raw), __float2half2_rn(1024.0f));
    const int kd        = ggml_sj_kvarn::k_ch_idx(d, SJQ_D, 128, 4);
    const half2 ks      = __ldg((const half2 *) (rec + kv.k_scale) + (kd >> 1));
    const half2 kz      = __ldg((const half2 *) (rec + kv.k_zero)  + (kd >> 1));
    const half2 ktok    = __half2half2(__ldg((const half *) (rec + kv.k_tok) + token));
    return __hmul2(__hfma2(code, ks, kz), ktok);
}

// Extract a single 4-bit code pair (d, d+1) from a fragment-order V payload (general fallback path).
static __device__ __forceinline__ half2 sjq_decode_v_pair_general(
        const char * __restrict__ rec, const fattn_sj_kvarn_ctx & kv, const int token, const int pair) {
    const int d  = 2 * pair;
    const int s  = token >> 4;
    const int tt = token & 15;
    const int c  = d >> 4;
    const int dd = d & 15; // even
    const int t_lane = (tt >> 1) & 3;
    const int e_t    = tt & 1;
    const int l_hi_t = 2 * (tt >> 3);
    const int dd_m8  = dd & 7; // even: 0, 2, 4, 6
    const int l_c    = (dd >> 3) + l_hi_t;
    const int nib    = l_c + 4 * e_t;
    const uint32_t * v_base = (const uint32_t *) (rec + kv.v_payload) + (s * 16 + c) * 32 + t_lane;
    const uint32_t w0 = __ldg(v_base + 4 * dd_m8);
    const uint32_t w1 = __ldg(v_base + 4 * (dd_m8 + 1));
    const uint32_t packed = ((w0 >> (4 * nib)) & 0xFU) | (((w1 >> (4 * nib)) & 0xFU) << 16);
    const half2 code = __hsub2(sjq_u32_to_h2(packed | 0x64006400U), __float2half2_rn(1024.0f));
    const half2 vs   = __half2half2(__ldg((const half *) (rec + kv.v_scale) + token));
    const half2 vz   = __half2half2(__ldg((const half *) (rec + kv.v_zero)  + token));
    const half2 vch  = __halves2half2(
        __ldg((const half *) (rec + kv.v_ch) + ggml_sj_kvarn::v_ch_idx(d,     SJQ_D, 128, 4)),
        __ldg((const half *) (rec + kv.v_ch) + ggml_sj_kvarn::v_ch_idx(d + 1, SJQ_D, 128, 4)));
    return __hmul2(__hfma2(code, vs, vz), vch);
}

// Fast coalesced K decoder for 32-row tile (8 QSA 4-token pools) directly into swizzled tile_KV.
// Skips strips with zero live queries. For every aligned 4-token pool inside a sealed 128-token
// SJ-KVaRN record, issues 8 coalesced 64-byte loads/warp and LOP3 nibble extraction (4x fewer
// global loads and zero I2F/F2F conversions).
template <int NWARPS>
static __device__ __forceinline__ void sjq_decode_k_tile(
        const char * __restrict__ K_base,
        const fattn_sj_kvarn_ctx & kv,
        const size_t k_row_stride,
        const int32_t * __restrict__ tile_idx,
        const int live_strip0,
        const int live_strip1,
        const float tq6_mag,
        half2 * __restrict__ tile_KV) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const half2 h2_1024 = __float2half2_rn(1024.0f);

    for (int quad = warp; quad < SJQ_NBATCH / 4; quad += NWARPS) {
        const int strip = quad >> 2; // 0 for quads 0..3 (rows 0..15), 1 for quads 4..7 (rows 16..31)
        if ((strip == 0 && !live_strip0) || (strip == 1 && !live_strip1)) {
            continue;
        }
        const int r0 = quad * 4;
        const int32_t p0 = tile_idx[r0 + 0];
        const int32_t p1 = tile_idx[r0 + 1];
        const int32_t p2 = tile_idx[r0 + 2];
        const int32_t p3 = tile_idx[r0 + 3];

        // Fast path: aligned 4-token QSA pool inside one sealed 128-token record.
        if (kv.G == 128 && (((uintptr_t) kv.body & 7) == 0) && ((kv.rec_stride & 7) == 0) && p0 >= kv.S && p0 < kv.B &&
                (((p0 - kv.S) & 3) == 0) &&
                p1 == p0 + 1 && p2 == p0 + 2 && p3 == p0 + 3) {
            const int rel   = p0 - kv.S;
            const int group = rel >> 7;
            const int tok0  = rel & 127;
            const int s     = tok0 >> 4;
            const int t_hi  = (tok0 >> 3) & 1;
            const int lbase = 4 * (tok0 & 7); // 0 or 16
            const char * rec = fattn_sj_kvarn_rec(kv, group);

            const uint2 ktok_u2 = __ldg((const uint2 *) ((const half *) (rec + kv.k_tok) + tok0));
            const half2 ktok01  = sjq_u32_to_h2(ktok_u2.x);
            const half2 ktok23  = sjq_u32_to_h2(ktok_u2.y);

            const int c_sub = lane >> 4;   // 0 or 1 (2 channel tiles in parallel per warp)
            const int l16   = lane & 15;   // 0..15
            const int q     = l16 >> 2;    // token 0..3 within quad
            const int j4    = l16 & 3;     // channel pair 0..3 within 8-channel half
            const half2 ktok_q = (q == 0) ? __low2half2(ktok01) :
                                 (q == 1) ? __high2half2(ktok01) :
                                 (q == 2) ? __low2half2(ktok23) :
                                            __high2half2(ktok23);

            const uint32_t * k_strip = (const uint32_t *) rec + (s * 16) * 32 + lbase + l16;
            const half * ks_base     = (const half *) (rec + kv.k_scale) + j4 * 64;
            const half * kz_base     = (const half *) (rec + kv.k_zero)  + j4 * 64;

#pragma unroll
            for (int c_base = 0; c_base < 16; c_base += 2) {
                const int c = c_base + c_sub;
                const uint32_t w   = __ldg(k_strip + c * 32);
                const uint32_t w_s = t_hi ? (w >> 4) : w;
                const half2 c_lo   = __hsub2(sjq_u32_to_h2(sjq_lop3_and_or(w_s,      0x000F000FU, 0x64006400U)), h2_1024);
                const half2 c_hi   = __hsub2(sjq_u32_to_h2(sjq_lop3_and_or(w_s >> 8, 0x000F000FU, 0x64006400U)), h2_1024);

                const uint2 ks_u2  = __ldg((const uint2 *) (ks_base + c * 4));
                const uint2 kz_u2  = __ldg((const uint2 *) (kz_base + c * 4));

                const half2 k_lo = __hmul2(__hfma2(c_lo, sjq_u32_to_h2(ks_u2.x), sjq_u32_to_h2(kz_u2.x)), ktok_q);
                const half2 k_hi = __hmul2(__hfma2(c_hi, sjq_u32_to_h2(ks_u2.y), sjq_u32_to_h2(kz_u2.y)), ktok_q);

                sjq_store_swz_h2(tile_KV, r0 + q, c * 8 + j4,     k_lo);
                sjq_store_swz_h2(tile_KV, r0 + q, c * 8 + j4 + 4, k_hi);
            }
            continue;
        }

        // General per-row fallback (sink, ring, CLOCK resident map, or non-aligned quad).
        const int32_t p[4] = { p0, p1, p2, p3 };
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int32_t pq = p[q];
            const int r = r0 + q;
            if (pq < 0) {
#pragma unroll
                for (int iter = 0; iter < 4; ++iter) {
                    sjq_store_swz_h2(tile_KV, r, lane + iter * 32, make_half2(0.0f, 0.0f));
                }
            } else if (pq >= kv.S && pq < kv.B) {
                const int group  = (pq - kv.S) / kv.G;
                const int token  = (pq - kv.S) % kv.G;
                const char * rec = fattn_sj_kvarn_rec(kv, group);
#pragma unroll
                for (int iter = 0; iter < 4; ++iter) {
                    const int pair = lane + iter * 32;
                    sjq_store_swz_h2(tile_KV, r, pair, sjq_decode_k_pair_general(rec, kv, token, pair));
                }
            } else {
                const int  row      = pq < kv.S ? pq : kv.S + (pq - kv.S) % kv.cap;
                const bool f16_sink = pq < kv.S && kv.sink_type == GGML_TYPE_F16;
                const char * kr     = f16_sink ? fattn_sj_kvarn_sink_row(K_base, kv, k_row_stride, row, false)
                                               : K_base + (size_t) row * k_row_stride;
                const int tk        = f16_sink ? GGML_TYPE_F16 : kv.type_k;
#pragma unroll
                for (int iter = 0; iter < 4; ++iter) {
                    const int pair = lane + iter * 32;
                    sjq_store_swz_h2(tile_KV, r, pair, fattn_sj_kvarn_ring_pair_warp(kr, pair, tk, tq6_mag));
                }
            }
        }
    }
}

// Fast coalesced V decoder for 32-row tile (8 QSA 4-token pools) directly into swizzled tile_KV.
// For every aligned 4-token pool inside a sealed 128-token record, issues only 4 uint2 loads/lane
// across all 256 channels x 4 tokens (8x fewer global loads than scalar nibble decode), dequantizes
// in half2, and exchanges even/odd channel lanes via 1 warp shuffle to write swizzled half2 pairs.
template <int NWARPS>
static __device__ __forceinline__ void sjq_decode_v_tile(
        const char * __restrict__ V_base,
        const fattn_sj_kvarn_ctx & kv,
        const size_t v_row_stride,
        const int32_t * __restrict__ tile_idx,
        const int live_strip0,
        const int live_strip1,
        const float tq6_mag,
        half2 * __restrict__ tile_KV) {
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const half2 h2_1024 = __float2half2_rn(1024.0f);

    for (int quad = warp; quad < SJQ_NBATCH / 4; quad += NWARPS) {
        const int strip = quad >> 2;
        if ((strip == 0 && !live_strip0) || (strip == 1 && !live_strip1)) {
            continue;
        }
        const int r0 = quad * 4;
        const int32_t p0 = tile_idx[r0 + 0];
        const int32_t p1 = tile_idx[r0 + 1];
        const int32_t p2 = tile_idx[r0 + 2];
        const int32_t p3 = tile_idx[r0 + 3];

        // Fast path: aligned 4-token QSA pool inside one sealed 128-token record.
        if (kv.G == 128 && (((uintptr_t) kv.body & 7) == 0) && ((kv.rec_stride & 7) == 0) && p0 >= kv.S && p0 < kv.B &&
                (((p0 - kv.S) & 3) == 0) &&
                p1 == p0 + 1 && p2 == p0 + 2 && p3 == p0 + 3) {
            const int rel         = p0 - kv.S;
            const int group       = rel >> 7;
            const int tok0        = rel & 127;
            const int s           = tok0 >> 4;
            const int t_hi        = (tok0 >> 3) & 1;
            const int t_pair_base = (tok0 >> 1) & 2; // 0 or 2 (always even -> 8-byte aligned uint2)
            const char * rec      = fattn_sj_kvarn_rec(kv, group);

            const uint2 vs_u2 = __ldg((const uint2 *) ((const half *) (rec + kv.v_scale) + tok0));
            const uint2 vz_u2 = __ldg((const uint2 *) ((const half *) (rec + kv.v_zero)  + tok0));
            const half2 vs01  = sjq_u32_to_h2(vs_u2.x);
            const half2 vs23  = sjq_u32_to_h2(vs_u2.y);
            const half2 vz01  = sjq_u32_to_h2(vz_u2.x);
            const half2 vz23  = sjq_u32_to_h2(vz_u2.y);

            const int c_sub = lane >> 3;  // 0..3 (4 channel tiles in parallel per warp)
            const int dd_m8 = lane & 7;   // 0..7
            const int odd   = dd_m8 & 1;
            const int d_off = dd_m8 >> 1; // 0..3 (half2 pair within 8-channel half)

            const uint32_t * v_strip = (const uint32_t *) (rec + kv.v_payload) + (s * 16) * 32 + 4 * dd_m8 + t_pair_base;
            const half * vch_base    = (const half *) (rec + kv.v_ch) + dd_m8 * 32;

#pragma unroll
            for (int c_base = 0; c_base < 16; c_base += 4) {
                const int c = c_base + c_sub;
                const uint2 vw = __ldg((const uint2 *) (v_strip + c * 32));
                const uint32_t w0 = t_hi ? (vw.x >> 8) : vw.x;
                const uint32_t w1 = t_hi ? (vw.y >> 8) : vw.y;

                const half2 vch_p  = __ldg((const half2 *) (vch_base + c * 2));
                const half2 vch_lo = __low2half2(vch_p);
                const half2 vch_hi = __high2half2(vch_p);

                const half2 c_lo_01 = __hsub2(sjq_u32_to_h2(sjq_lop3_and_or(w0,      0x000F000FU, 0x64006400U)), h2_1024);
                const half2 c_hi_01 = __hsub2(sjq_u32_to_h2(sjq_lop3_and_or(w0 >> 4, 0x000F000FU, 0x64006400U)), h2_1024);
                const half2 c_lo_23 = __hsub2(sjq_u32_to_h2(sjq_lop3_and_or(w1,      0x000F000FU, 0x64006400U)), h2_1024);
                const half2 c_hi_23 = __hsub2(sjq_u32_to_h2(sjq_lop3_and_or(w1 >> 4, 0x000F000FU, 0x64006400U)), h2_1024);

                const half2 v_lo_01 = __hmul2(__hfma2(c_lo_01, vs01, vz01), vch_lo);
                const half2 v_hi_01 = __hmul2(__hfma2(c_hi_01, vs01, vz01), vch_hi);
                const half2 v_lo_23 = __hmul2(__hfma2(c_lo_23, vs23, vz23), vch_lo);
                const half2 v_hi_23 = __hmul2(__hfma2(c_hi_23, vs23, vz23), vch_hi);

                // Exchange (dd_m8 even, dd_m8 odd) so even lane stores tokens (0, 1) and odd lane stores tokens (2, 3).
                const uint32_t send_lo = odd ? sjq_h2_to_u32(v_lo_01) : sjq_h2_to_u32(v_lo_23);
                const uint32_t send_hi = odd ? sjq_h2_to_u32(v_hi_01) : sjq_h2_to_u32(v_hi_23);
                const half2 recv_lo = sjq_u32_to_h2(__shfl_xor_sync(0xffffffffu, send_lo, 1));
                const half2 recv_hi = sjq_u32_to_h2(__shfl_xor_sync(0xffffffffu, send_hi, 1));

                const half2 a_lo = odd ? recv_lo : v_lo_01;
                const half2 b_lo = odd ? v_lo_23 : recv_lo;
                const half2 a_hi = odd ? recv_hi : v_hi_01;
                const half2 b_hi = odd ? v_hi_23 : recv_hi;

                const int r_out   = r0 + 2 * odd;
                const int pair_lo = c * 8 + d_off;
                const int pair_hi = pair_lo + 4;
                sjq_store_swz_h2(tile_KV, r_out + 0, pair_lo, __lows2half2(a_lo, b_lo));
                sjq_store_swz_h2(tile_KV, r_out + 1, pair_lo, __highs2half2(a_lo, b_lo));
                sjq_store_swz_h2(tile_KV, r_out + 0, pair_hi, __lows2half2(a_hi, b_hi));
                sjq_store_swz_h2(tile_KV, r_out + 1, pair_hi, __highs2half2(a_hi, b_hi));
            }
            continue;
        }

        // General per-row fallback.
        const int32_t p[4] = { p0, p1, p2, p3 };
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int32_t pq = p[q];
            const int r = r0 + q;
            if (pq < 0) {
#pragma unroll
                for (int iter = 0; iter < 4; ++iter) {
                    sjq_store_swz_h2(tile_KV, r, lane + iter * 32, make_half2(0.0f, 0.0f));
                }
            } else if (pq >= kv.S && pq < kv.B) {
                const int group  = (pq - kv.S) / kv.G;
                const int token  = (pq - kv.S) % kv.G;
                const char * rec = fattn_sj_kvarn_rec(kv, group);
#pragma unroll
                for (int iter = 0; iter < 4; ++iter) {
                    const int pair = lane + iter * 32;
                    sjq_store_swz_h2(tile_KV, r, pair, sjq_decode_v_pair_general(rec, kv, token, pair));
                }
            } else {
                const int  row      = pq < kv.S ? pq : kv.S + (pq - kv.S) % kv.cap;
                const bool f16_sink = pq < kv.S && kv.sink_type == GGML_TYPE_F16;
                const char * vr     = f16_sink ? fattn_sj_kvarn_sink_row(V_base, kv, v_row_stride, row, true)
                                               : V_base + (size_t) row * v_row_stride;
                const int tv        = f16_sink ? GGML_TYPE_F16 : kv.type_v;
#pragma unroll
                for (int iter = 0; iter < 4; ++iter) {
                    const int pair = lane + iter * 32;
                    sjq_store_swz_h2(tile_KV, r, pair, fattn_sj_kvarn_ring_pair_warp(vr, pair, tv, tq6_mag));
                }
            }
        }
    }
}

#if defined(AMPERE_MMA_AVAILABLE)

static __device__ __forceinline__ void sjq_mma_kq_scores(
        const half2 * __restrict__ tile_K,
        const tile<8, 8, half2>    Q_B[16],
        tile<16, 8, float>       & KQ_C,
        const int                  row0,
        const uint32_t             strip_mask,
        const float                logit_softcap,
        bool                     & vis_lo,
        bool                     & vis_hi) {
#pragma unroll
    for (int k_tile = 0; k_tile < 16; ++k_tile) {
        tile<16, 8, half2> K_A;
        load_ldmatrix<true>(K_A, tile_K, row0, k_tile * 8, SJQ_STRIDE_KV);
        mma(KQ_C, K_A, Q_B[k_tile]);
    }

    if (logit_softcap != 0.0f) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            KQ_C.x[l] = logit_softcap * tanhf(KQ_C.x[l]);
        }
    }

    const int i_lo = KQ_C.get_i(0);
    const int i_hi = KQ_C.get_i(2);
    vis_lo = ((strip_mask >> i_lo) & 1u) != 0u;
    vis_hi = ((strip_mask >> i_hi) & 1u) != 0u;
    if (!vis_lo) {
        KQ_C.x[0] = -INFINITY;
        KQ_C.x[1] = -INFINITY;
    }
    if (!vis_hi) {
        KQ_C.x[2] = -INFINITY;
        KQ_C.x[3] = -INFINITY;
    }
}

static __device__ __forceinline__ void sjq_mma_pv(
        const half2 * __restrict__ tile_V,
        const tile<8, 8, half2>  & P_B,
        tile<16, 8, float>         VKQ_C[16],
        const int                  row0) {
#pragma unroll
    for (int c_tile = 0; c_tile < 16; ++c_tile) {
        tile<16, 8, half2> V_A;
        load_ldmatrix_trans<true>(V_A, tile_V, row0, c_tile * 8, SJQ_STRIDE_KV);
        mma(VKQ_C[c_tile], V_A, P_B);
    }
}

#endif // AMPERE_MMA_AVAILABLE

template <int NCOLS1>
static __host__ __device__ constexpr size_t sjq_main_smem_bytes() {
    constexpr int NWARPS   = (NCOLS1 == 1) ? 2 : (NCOLS1 <= 4 ? 4 : 8);
    constexpr int NP       = (NCOLS1 <= 2) ? 2 : 1;
    constexpr int NCOLS    = NCOLS1 * SJQ_NCOLS2;
    constexpr size_t kv_b  = (size_t) SJQ_NBATCH * SJQ_STRIDE_KV * sizeof(half2); // 16,384 B
    constexpr size_t q_b   = (size_t) NCOLS * SJQ_STRIDE_Q * sizeof(half2);
    constexpr size_t comb_b = (NP == 2) ? ((size_t) NWARPS * SJQ_NCOLS2 * SJQ_COMB_STRIDE * sizeof(float)) : 0;
    constexpr size_t m1    = kv_b > q_b ? kv_b : q_b;
    return m1 > comb_b ? m1 : comb_b;
}

template <int NCOLS1, bool ROT_Q>
static __global__ void __launch_bounds__((NCOLS1 == 1 ? 64 : (NCOLS1 <= 4 ? 128 : 256)), (NCOLS1 == 1 ? 4 : (NCOLS1 <= 4 ? 2 : 1)))
q4_sjqsa_fused_splitk_kernel(
        const char    * __restrict__ Q_ptr,
        const char    * __restrict__ K_ptr,
        const char    * __restrict__ V_ptr,
        const char    * __restrict__ mask_ptr,
        const int32_t * __restrict__ kv_rows_ptr,
        const int32_t * __restrict__ kv_counts_ptr,
        const char    * __restrict__ sj_body_ptr,
        const int32_t * __restrict__ sj_desc_ptr,
        float         * __restrict__ partial_O,
        float2        * __restrict__ partial_meta,
        const float                  scale,
        const float                  logit_softcap,
        const int                    n_q,
        const int                    n_head,
        const int                    hkv,
        const int                    gqa_ratio,
        const int                    n_res,
        const int                    n_splits,
        const int                    ntiles_gqa,
        const size_t                 nb01, const size_t nb02, const size_t nb03,
        const size_t                 nb11, const size_t nb12,
        const size_t                 nb21, const size_t nb22,
        const size_t                 nb31_w, const size_t nb33_w, const int mask_ne3) {
#if defined(AMPERE_MMA_AVAILABLE)
    constexpr int NWARPS   = (NCOLS1 == 1) ? 2 : (NCOLS1 <= 4 ? 4 : 8);
    constexpr int NP       = (NCOLS1 <= 2) ? 2 : 1;
    constexpr int NTHREADS = NWARPS * 32;
    constexpr int NCOLS    = NCOLS1 * SJQ_NCOLS2;
    constexpr size_t MAIN_BYTES = sjq_main_smem_bytes<NCOLS1>();

    extern __shared__ __align__(16) char smem_raw[];
    half2    * tile_Q       = (half2 *) smem_raw;
    half2    * tile_KV      = (half2 *) smem_raw;
    char     * ctrl_base    = smem_raw + ((MAIN_BYTES + 15) & ~size_t(15));
    int32_t  * s_idx        = (int32_t *) ctrl_base;                  // [32] = 128 B
    uint32_t * s_mask       = (uint32_t *) (s_idx + SJQ_NBATCH);      // [8]  = 32 B
    int      * s_strip_live = (int *) (s_mask + 8);                   // [4]  = 16 B
    float2   * s_wmeta      = (float2 *) (s_strip_live + 4);          // [NWARPS * 8]

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;

    const int split_id = blockIdx.y;
    const int z_flat   = blockIdx.z;
    const int slice    = z_flat / (hkv * ntiles_gqa);
    const int rem_z    = z_flat % (hkv * ntiles_gqa);
    const int z_KV     = rem_z / ntiles_gqa;
    const int zt_gqa   = rem_z % ntiles_gqa;
    const int zt_Q     = z_KV * gqa_ratio + zt_gqa * SJQ_NCOLS2;

    const int cnt         = kv_counts_ptr ? max(0, min(n_res, __ldg(kv_counts_ptr + slice))) : n_res;
    const int iter_k_live = (cnt + SJQ_NBATCH - 1) / SJQ_NBATCH;
    const int kb_start    = (split_id * iter_k_live) / n_splits;
    const int kb_stop     = ((split_id + 1) * iter_k_live) / n_splits;

    if (kb_start >= kb_stop) {
        const int tid = warp * 32 + lane;
        for (int jc = tid; jc < NCOLS; jc += NTHREADS) {
            const int j = jc / SJQ_NCOLS2;
            const int c = jc % SJQ_NCOLS2;
            if (j < n_q && zt_gqa * SJQ_NCOLS2 + c < gqa_ratio) {
                const int head = zt_Q + c;
                const int64_t row_out = ((int64_t) slice * n_q + j) * n_head + head;
                partial_meta[row_out * n_splits + split_id] = make_float2(-INFINITY, 0.0f);
            }
        }
        return;
    }

    // 1. Load Q into tile_Q (applying fused 256-pt Hadamard rotation if ROT_Q) -> Q_B[16] registers.
    const char * Q_slice = Q_ptr + (size_t) slice * nb03;
    for (int jc = warp; jc < NCOLS; jc += NWARPS) {
        const int j = jc / SJQ_NCOLS2;
        const int c = jc % SJQ_NCOLS2;
        if (j < n_q && zt_gqa * SJQ_NCOLS2 + c < gqa_ratio) {
            const float2 * q_row = (const float2 *) (Q_slice + (size_t) j * nb01 + (size_t) (zt_Q + c) * nb02);
            float2 v[4];
#pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                v[iter] = q_row[lane + iter * 32];
            }
            if constexpr (ROT_Q) {
                sj_kvarn_rot256_f2x4(v, lane);
            }
#pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                tile_Q[jc * SJQ_STRIDE_Q + lane + iter * 32] = make_half2(v[iter].x * scale, v[iter].y * scale);
            }
        } else {
#pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                tile_Q[jc * SJQ_STRIDE_Q + lane + iter * 32] = make_half2(0.0f, 0.0f);
            }
        }
    }
    __syncthreads();

    const int my_j    = warp / NP;
    const int my_part = warp % NP;
    tile<8, 8, half2> Q_B[16];
#pragma unroll
    for (int k_tile = 0; k_tile < 16; ++k_tile) {
        load_ldmatrix(Q_B[k_tile], tile_Q + my_j * SJQ_NCOLS2 * SJQ_STRIDE_Q + k_tile * 8, SJQ_STRIDE_Q);
    }
    __syncthreads(); // tile_Q dead; tile_KV owns smem_raw.

    tile<16, 8, float> VKQ_C[16];
    float KQ_max[2]    = { -FLT_MAX / 2.0f, -FLT_MAX / 2.0f };
    float KQ_rowsum[2] = { 0.0f, 0.0f };

    const int32_t  * rows_s = kv_rows_ptr + (int64_t) slice * n_res;
    const uint32_t * mask_s = mask_ptr ? ((const uint32_t *) mask_ptr + (size_t) (slice % mask_ne3) * nb33_w) : nullptr;
    const char     * K_head = K_ptr + (size_t) z_KV * nb12;
    const char     * V_head = V_ptr + (size_t) z_KV * nb22;

    const fattn_sj_kvarn_ctx kv = fattn_sj_kvarn_make_ctx(sj_body_ptr, sj_desc_ptr, z_KV, SJQ_D, 4, 4, nb12, nb22);
    const int visible_end = max(0, sj_desc_ptr[GGML_SJKVARN_DESC_N]);
    const float tq6_mag   = TQ6_CENTROIDS[32 + lane];

    // 2. Walk assigned 32-row KV tiles with aliased K-then-V SMEM decoding.
    for (int kb = kb_start; kb < kb_stop; ++kb) {
        if (warp == 0) {
            const int pos = kb * SJQ_NBATCH + lane;
            int32_t idx = -1;
            if (pos < cnt) {
                const int32_t raw = __ldg(rows_s + pos);
                if (raw >= 0 && raw < visible_end) {
                    idx = raw;
                }
            }
            s_idx[lane] = idx;
            const uint32_t vbits = __ballot_sync(0xffffffffu, idx >= 0);
            uint32_t mw = 0u;
            if (lane < NCOLS1) {
                if (lane < n_q) {
                    mw = mask_s ? (__ldg(mask_s + (size_t) lane * nb31_w + kb) & vbits) : vbits;
                }
                s_mask[lane] = mw;
            }
            const uint32_t any0 = __ballot_sync(0xffffffffu, (mw & 0x0000ffffu) != 0u);
            const uint32_t any1 = __ballot_sync(0xffffffffu, (mw & 0xffff0000u) != 0u);
            if (lane == 0) {
                s_strip_live[0] = (any0 != 0u) ? 1 : 0;
                s_strip_live[1] = (any1 != 0u) ? 1 : 0;
            }
        }
        __syncthreads();

        const int live0 = s_strip_live[0];
        const int live1 = s_strip_live[1];
        if ((live0 | live1) == 0) {
            __syncthreads();
            continue;
        }

        // Phase A: Decode K into tile_KV -> KQ MMA + online softmax.
        sjq_decode_k_tile<NWARPS>(K_head, kv, nb11, s_idx, live0, live1, tq6_mag, tile_KV);
        __syncthreads();

        const uint32_t mw = (my_j < n_q) ? s_mask[my_j] : 0u;
        constexpr int NSTRIPS = 2 / NP;
        tile<16, 8, float> KQ_C[NSTRIPS];
        tile<8, 8, half2>  P_B[NSTRIPS];
        bool strip_live[NSTRIPS];
        bool vis_lo[NSTRIPS];
        bool vis_hi[NSTRIPS];
        bool any_live = false;
#pragma unroll
        for (int s = 0; s < NSTRIPS; ++s) {
            const int strip = (NP == 2) ? my_part : s;
            const uint32_t sm = (mw >> (strip * 16)) & 0xffffu;
            strip_live[s] = (sm != 0u);
            vis_lo[s] = false;
            vis_hi[s] = false;
            if (strip_live[s]) {
                any_live = true;
                sjq_mma_kq_scores(tile_KV, Q_B, KQ_C[s], strip * 16, sm, logit_softcap, vis_lo[s], vis_hi[s]);
            }
        }
        if (any_live) {
            float KQ_max_new[2];
#pragma unroll
            for (int col = 0; col < 2; ++col) {
                float m = -INFINITY;
#pragma unroll
                for (int s = 0; s < NSTRIPS; ++s) {
                    if (strip_live[s]) {
                        m = fmaxf(m, fmaxf(KQ_C[s].x[0 + col], KQ_C[s].x[2 + col]));
                    }
                }
#pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
                }
                KQ_max_new[col] = fmaxf(KQ_max[col], m);
            }
#pragma unroll
            for (int col = 0; col < 2; ++col) {
                if (KQ_max_new[col] > -FLT_MAX / 2.0f) {
                    const float diff  = KQ_max[col] - KQ_max_new[col];
                    const float scale = (KQ_max[col] > -FLT_MAX / 2.0f && diff >= SOFTMAX_FTZ_THRESHOLD) ? expf(diff) : 0.0f;
                    KQ_rowsum[col] *= scale;
#pragma unroll
                    for (int c_tile = 0; c_tile < 16; ++c_tile) {
                        VKQ_C[c_tile].x[0 + col] *= scale;
                        VKQ_C[c_tile].x[2 + col] *= scale;
                    }
                    KQ_max[col] = KQ_max_new[col];
#pragma unroll
                    for (int s = 0; s < NSTRIPS; ++s) {
                        if (strip_live[s]) {
                            const float p0 = vis_lo[s] ? expf(KQ_C[s].x[0 + col] - KQ_max[col]) : 0.0f;
                            const float p2 = vis_hi[s] ? expf(KQ_C[s].x[2 + col] - KQ_max[col]) : 0.0f;
                            KQ_C[s].x[0 + col] = p0;
                            KQ_C[s].x[2 + col] = p2;
                            KQ_rowsum[col] += p0 + p2;
                        }
                    }
                } else {
#pragma unroll
                    for (int s = 0; s < NSTRIPS; ++s) {
                        KQ_C[s].x[0 + col] = 0.0f;
                        KQ_C[s].x[2 + col] = 0.0f;
                    }
                }
            }
#pragma unroll
            for (int s = 0; s < NSTRIPS; ++s) {
                if (strip_live[s]) {
                    P_B[s] = get_transposed(get_half2(KQ_C[s]));
                }
            }
        }
        __syncthreads();

        // Phase B: Decode V into the same aliased tile_KV -> PV MMA.
        sjq_decode_v_tile<NWARPS>(V_head, kv, nb21, s_idx, live0, live1, tq6_mag, tile_KV);
        __syncthreads();

#pragma unroll
        for (int s = 0; s < 2 / NP; ++s) {
            if (strip_live[s]) {
                const int strip = (NP == 2) ? my_part : s;
                sjq_mma_pv(tile_KV, P_B[s], VKQ_C, strip * 16);
            }
        }
        __syncthreads();
    }

    // 3. Warp rowsum reduction + partial output store.
#pragma unroll
    for (int col = 0; col < 2; ++col) {
#pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            KQ_rowsum[col] += __shfl_xor_sync(0xffffffffu, KQ_rowsum[col], off);
        }
    }

    if constexpr (NP == 1) {
        if (my_j < n_q) {
            const int c0 = 2 * (lane & 3);
            const int c1 = c0 + 1;
            const int d0 = lane >> 2;
            const bool valid0 = (zt_gqa * SJQ_NCOLS2 + c0 < gqa_ratio);
            const bool valid1 = (zt_gqa * SJQ_NCOLS2 + c1 < gqa_ratio);
            const int64_t row_out0 = ((int64_t) slice * n_q + my_j) * n_head + (zt_Q + c0);
            const int64_t row_out1 = ((int64_t) slice * n_q + my_j) * n_head + (zt_Q + c1);

            if (lane < 4) {
                if (valid0) {
                    partial_meta[row_out0 * n_splits + split_id] = make_float2(KQ_max[0], KQ_rowsum[0]);
                }
                if (valid1) {
                    partial_meta[row_out1 * n_splits + split_id] = make_float2(KQ_max[1], KQ_rowsum[1]);
                }
            }
            if (valid0 && KQ_rowsum[0] > 0.0f) {
                float * o0 = partial_O + (row_out0 * n_splits + split_id) * SJQ_D;
#pragma unroll
                for (int ct = 0; ct < 16; ++ct) {
                    o0[ct * 16 + d0]     = VKQ_C[ct].x[0];
                    o0[ct * 16 + d0 + 8] = VKQ_C[ct].x[2];
                }
            }
            if (valid1 && KQ_rowsum[1] > 0.0f) {
                float * o1 = partial_O + (row_out1 * n_splits + split_id) * SJQ_D;
#pragma unroll
                for (int ct = 0; ct < 16; ++ct) {
                    o1[ct * 16 + d0]     = VKQ_C[ct].x[1];
                    o1[ct * 16 + d0 + 8] = VKQ_C[ct].x[3];
                }
            }
        }
    } else {
        float * s_comb = (float *) smem_raw;
        const int c0 = 2 * (lane & 3);
        const int c1 = c0 + 1;
        const int d0 = lane >> 2;
        if (lane < 4) {
            s_wmeta[warp * SJQ_NCOLS2 + c0] = make_float2(KQ_max[0], KQ_rowsum[0]);
            s_wmeta[warp * SJQ_NCOLS2 + c1] = make_float2(KQ_max[1], KQ_rowsum[1]);
        }
        float * my_buf0 = s_comb + (warp * SJQ_NCOLS2 + c0) * SJQ_COMB_STRIDE;
        float * my_buf1 = s_comb + (warp * SJQ_NCOLS2 + c1) * SJQ_COMB_STRIDE;
#pragma unroll
        for (int ct = 0; ct < 16; ++ct) {
            my_buf0[ct * 16 + d0]     = VKQ_C[ct].x[0];
            my_buf0[ct * 16 + d0 + 8] = VKQ_C[ct].x[2];
            my_buf1[ct * 16 + d0]     = VKQ_C[ct].x[1];
            my_buf1[ct * 16 + d0 + 8] = VKQ_C[ct].x[3];
        }
        __syncthreads();

        if (my_part == 0 && my_j < n_q) {
            const int w0 = my_j * 2;
            const int w1 = w0 + 1;
            for (int c = 0; c < SJQ_NCOLS2; ++c) {
                if (zt_gqa * SJQ_NCOLS2 + c >= gqa_ratio) {
                    break;
                }
                const float2 m0 = s_wmeta[w0 * SJQ_NCOLS2 + c];
                const float2 m1 = s_wmeta[w1 * SJQ_NCOLS2 + c];
                const bool has0 = m0.y > 0.0f;
                const bool has1 = m1.y > 0.0f;
                const int64_t row_out = ((int64_t) slice * n_q + my_j) * n_head + (zt_Q + c);
                if (!has0 && !has1) {
                    if (lane == 0) {
                        partial_meta[row_out * n_splits + split_id] = make_float2(-INFINITY, 0.0f);
                    }
                    continue;
                }
                const float mmax = has0 && has1 ? fmaxf(m0.x, m1.x) : (has0 ? m0.x : m1.x);
                const float s0   = has0 ? expf(m0.x - mmax) : 0.0f;
                const float s1   = has1 ? expf(m1.x - mmax) : 0.0f;
                const float rsum = s0 * m0.y + s1 * m1.y;
                if (lane == 0) {
                    partial_meta[row_out * n_splits + split_id] = make_float2(mmax, rsum);
                }
                const float * b0 = s_comb + (w0 * SJQ_NCOLS2 + c) * SJQ_COMB_STRIDE;
                const float * b1 = s_comb + (w1 * SJQ_NCOLS2 + c) * SJQ_COMB_STRIDE;
                float * dst_o = partial_O + (row_out * n_splits + split_id) * SJQ_D;
#pragma unroll
                for (int d = lane; d < SJQ_D; d += 32) {
                    dst_o[d] = s0 * b0[d] + s1 * b1[d];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, kv_rows_ptr, kv_counts_ptr, sj_body_ptr, sj_desc_ptr,
        partial_O, partial_meta, scale, logit_softcap, n_q, n_head, hkv, gqa_ratio, n_res,
        n_splits, ntiles_gqa, nb01, nb02, nb03, nb11, nb12, nb21, nb22, nb31_w, nb33_w, mask_ne3);
    NO_DEVICE_CODE;
#endif
}

template <bool ROT_OUT>
static __global__ void __launch_bounds__(SJQ_D, 1) q4_sjqsa_fused_merge_kernel(
        const float  * __restrict__ partial_O,
        const float2 * __restrict__ partial_meta,
        const float  * __restrict__ sinks_ptr,
        float        * __restrict__ dst_ptr,
        const int                   n_splits) {
    const int n_q    = gridDim.x;
    const int n_head = gridDim.y;
    const int j      = blockIdx.x;
    const int head   = blockIdx.y;
    const int slice  = blockIdx.z;
    const int tid    = threadIdx.x;

    const int64_t row_out = ((int64_t) slice * n_q + j) * n_head + head;
    const float  * o_row  = partial_O    + row_out * n_splits * SJQ_D;
    const float2 * m_row  = partial_meta + row_out * n_splits;
    float        * dst    = dst_ptr      + row_out * SJQ_D;

    extern __shared__ float2 s_meta[];
    for (int i = tid; i < 2 * n_splits; i += SJQ_D) {
        ((float *) s_meta)[i] = ((const float *) m_row)[i];
    }
    __syncthreads();

    float kqmax = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        if (s_meta[s].y > 0.0f) {
            kqmax = fmaxf(kqmax, s_meta[s].x);
        }
    }
    if (sinks_ptr != nullptr) {
        kqmax = fmaxf(kqmax, sinks_ptr[head]);
    }

    float num = 0.0f;
    float den = 0.0f;
    if (kqmax > -INFINITY) {
        for (int s = 0; s < n_splits; ++s) {
            const float2 m = s_meta[s];
            if (m.y > 0.0f) {
                const float w = expf(m.x - kqmax);
                num += w * o_row[(size_t) s * SJQ_D + tid];
                den += w * m.y;
            }
        }
        if (sinks_ptr != nullptr) {
            den += expf(sinks_ptr[head] - kqmax);
        }
    }

    float out_val = (den > 0.0f) ? (num / den) : 0.0f;
    if constexpr (ROT_OUT) {
        __shared__ float rot_buf[SJQ_D];
        out_val = sj_kvarn_rot256_block(out_val, tid, rot_buf);
    }
    dst[tid] = out_val;
}

static int sjq_choose_splits(const int device, const ggml_tensor * dst) {
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * kv_rows = ggml_flash_attn_ext_get_kv_rows(dst);

    const int nsm        = ggml_cuda_info().devices[device].nsm;
    const int n_q        = (int) Q->ne[1];
    const int n_head     = (int) Q->ne[2];
    const int n_slices   = (int) Q->ne[3];
    const int hkv        = (int) K->ne[2];
    const int gqa_ratio  = n_head / hkv;
    const int ntiles_gqa = (gqa_ratio + SJQ_NCOLS2 - 1) / SJQ_NCOLS2;
    const int ntiles_out = std::max(1, n_slices * hkv * ntiles_gqa);
    const int ntiles_kv  = std::max(1, (int) ((kv_rows->ne[0] + SJQ_NBATCH - 1) / SJQ_NBATCH));

    // Target full SM occupancy matching __launch_bounds__ (4 CTAs/SM for T=1, 2 for T=2..4, 1 for T=5..8; 0 stack spills).
    const int target_wave = (n_q == 1) ? (nsm * 4) : (n_q <= 4 ? (nsm * 2) : nsm);
    int n_splits = std::max(1, target_wave / ntiles_out);
    n_splits = std::min(n_splits, std::min(128, ntiles_kv));
    const size_t per_split_bytes = (size_t) n_slices * n_q * n_head * (SJQ_D * sizeof(float) + sizeof(float2));
    while (n_splits > 1 && (size_t) n_splits * per_split_bytes > (size_t(16) << 20)) {
        n_splits = std::max(1, n_splits / 2);
    }
    return n_splits;
}

static size_t sjq_partial_bytes(const ggml_tensor * dst, const int n_splits) {
    const ggml_tensor * Q = dst->src[0];
    const size_t n_rows   = (size_t) Q->ne[3] * Q->ne[1] * Q->ne[2];
    const size_t o_bytes  = GGML_PAD(n_rows * (size_t) n_splits * SJQ_D * sizeof(float), 128);
    const size_t m_bytes  = GGML_PAD(n_rows * (size_t) n_splits * sizeof(float2), 128);
    return o_bytes + m_bytes;
}

template <int NCOLS1, bool ROT_Q>
static void sjq_launch_case(
        const ggml_tensor * dst,
        const char        * sj_body_ptr,
        float             * partial_O,
        float2            * partial_meta,
        const int           n_splits,
        const float         scale,
        const float         logit_softcap,
        cudaStream_t        stream) {
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = ggml_flash_attn_ext_get_kv_rows(dst);
    const ggml_tensor * counts  = ggml_flash_attn_ext_get_kv_rows_counts(dst);

    constexpr int NWARPS = (NCOLS1 == 1) ? 2 : (NCOLS1 <= 4 ? 4 : 8);
    constexpr size_t MAIN_BYTES = sjq_main_smem_bytes<NCOLS1>();
    const size_t smem_bytes = ((MAIN_BYTES + 15) & ~size_t(15))
        + SJQ_NBATCH * sizeof(int32_t)
        + 8 * sizeof(uint32_t)
        + 4 * sizeof(int)
        + (NWARPS * SJQ_NCOLS2) * sizeof(float2);

    const int n_q        = (int) Q->ne[1];
    const int n_head     = (int) Q->ne[2];
    const int n_slices   = (int) Q->ne[3];
    const int hkv        = (int) K->ne[2];
    const int gqa_ratio  = n_head / hkv;
    const int ntiles_gqa = (gqa_ratio + SJQ_NCOLS2 - 1) / SJQ_NCOLS2;

    const dim3 grid(1, n_splits, n_slices * hkv * ntiles_gqa);
    const dim3 block(32, NWARPS, 1);

    q4_sjqsa_fused_splitk_kernel<NCOLS1, ROT_Q><<<grid, block, smem_bytes, stream>>>(
        (const char *) Q->data,
        (const char *) K->data,
        (const char *) V->data,
        mask ? (const char *) mask->data : nullptr,
        (const int32_t *) kv_rows->data,
        counts ? (const int32_t *) counts->data : nullptr,
        sj_body_ptr,
        (const int32_t *) dst->src[6]->data,
        partial_O,
        partial_meta,
        scale,
        logit_softcap,
        n_q, n_head, hkv, gqa_ratio,
        (int) kv_rows->ne[0], n_splits, ntiles_gqa,
        Q->nb[1], Q->nb[2], Q->nb[3],
        K->nb[1], K->nb[2],
        V->nb[1], V->nb[2],
        mask ? (mask->nb[1] / sizeof(uint32_t)) : 0,
        mask ? (mask->nb[3] / sizeof(uint32_t)) : 0,
        mask ? (int) mask->ne[3] : 1);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

bool ggml_cuda_q4_sjqsa_fused_supported(int device, const ggml_tensor * dst) {
    if (!ggml_cuda_q4_sjqsa_fused_enabled() || !dst || dst->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * body    = dst->src[5];
    const ggml_tensor * desc    = dst->src[6];
    const ggml_tensor * kv_rows = ggml_flash_attn_ext_get_kv_rows(dst);
    const ggml_tensor * counts  = ggml_flash_attn_ext_get_kv_rows_counts(dst);

    if (!Q || !K || !V || !body || !desc || !kv_rows) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!ampere_mma_available(cc)) {
        return false;
    }
    if (Q->ne[1] < 1 || Q->ne[1] > 8 || Q->ne[3] < 1 || Q->ne[3] > 32) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            Q->nb[0] != sizeof(float) || (Q->nb[1] % 8) != 0 || (Q->nb[2] % 8) != 0 ||
            (Q->ne[3] > 1 && (Q->nb[3] % 8) != 0) || !ggml_is_contiguous(dst) ||
            Q->ne[0] != SJQ_D || K->ne[0] != SJQ_D || V->ne[0] != SJQ_D || dst->ne[0] != SJQ_D) {
        return false;
    }
    if (K->ne[2] <= 0 || K->ne[2] > 65535 || K->ne[2] != V->ne[2] || Q->ne[2] % K->ne[2] != 0 ||
            K->ne[3] != 1 || V->ne[3] != 1) {
        return false;
    }
    const int64_t gqa_ratio  = Q->ne[2] / K->ne[2];
    const int64_t ntiles_gqa = (gqa_ratio + SJQ_NCOLS2 - 1) / SJQ_NCOLS2;
    if (Q->ne[3] * K->ne[2] * ntiles_gqa > 65535) {
        return false;
    }
    // Resident/CLOCK bodies use tagged device-map pointers handled by the generic path.
    const ggml_tensor * body_root = body;
    while (body_root->view_src) {
        body_root = body_root->view_src;
    }
    if (body_root->buffer && ggml_cuda_qsa_resident_is_buft(ggml_backend_buffer_get_type(body_root->buffer))) {
        return false;
    }
    if (dst->src[7] != nullptr || (dst->src[8] != nullptr && counts == nullptr) ||
            ggml_flash_attn_ext_get_lsa_block(dst) != 0 ||
            ggml_flash_attn_ext_get_sj_kvarn_streams(dst, nullptr, 0) > 0) {
        return false;
    }
    if (ggml_get_op_params_i32(dst, 5) != ((4 << 8) | 4) ||
            ggml_get_op_params_i32(dst, 7) != GGML_TYPE_F32 ||
            ggml_get_op_params_i32(dst, 6) <= 0) {
        return false;
    }
    if ((K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0 && K->type != GGML_TYPE_TQ6_0) || V->type != K->type) {
        return false;
    }
    if (ggml_cuda_fattn_sj_kvarn_rot(dst) && !ggml_cuda_fattn_sj_kvarn_rot_q_aligned(Q)) {
        return false;
    }
    if (kv_rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(kv_rows) ||
            kv_rows->ne[0] <= 0 || kv_rows->ne[0] % SJQ_NBATCH != 0 || kv_rows->ne[1] != Q->ne[3]) {
        return false;
    }
    if (counts && (counts->type != GGML_TYPE_I32 || !ggml_is_contiguous(counts) || ggml_nelements(counts) != Q->ne[3])) {
        return false;
    }
    if (sinks && (sinks->type != GGML_TYPE_F32 || !ggml_is_contiguous(sinks) || sinks->ne[0] != Q->ne[2])) {
        return false;
    }
    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    if (max_bias != 0.0f) {
        return false;
    }
    if (mask != nullptr) {
        if (mask->type != GGML_TYPE_I32 || mask->ne[2] != 1 ||
                (mask->ne[3] != 1 && mask->ne[3] != Q->ne[3]) ||
                mask->ne[1] < Q->ne[1] || mask->ne[0] * 32 < kv_rows->ne[0] ||
                (mask->nb[1] & 3) != 0 || (mask->ne[3] > 1 && (mask->nb[3] & 3) != 0)) {
            return false;
        }
    }
    return true;
}

size_t ggml_cuda_q4_sjqsa_fused_alloc_size(int device, const ggml_tensor * dst) {
    if (!ggml_cuda_q4_sjqsa_fused_supported(device, dst)) {
        return ggml_nbytes(dst);
    }
    const int n_splits = sjq_choose_splits(device, dst);
    return GGML_PAD(ggml_nbytes(dst), 128) + sjq_partial_bytes(dst, n_splits);
}

bool ggml_cuda_q4_sjqsa_fused_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!ggml_cuda_q4_sjqsa_fused_supported(ctx.device, dst)) {
        return false;
    }
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * sinks = dst->src[4];
    const bool rot_sj         = ggml_cuda_fattn_sj_kvarn_rot(dst);
    const char * sj_body_ptr  = ggml_cuda_qsa_resident_body(dst->src[5]);

    if (((uintptr_t) Q->data % 8) != 0 || ((uintptr_t) sj_body_ptr % 8) != 0) {
        return false;
    }

    const int n_splits   = sjq_choose_splits(ctx.device, dst);
    const size_t n_rows  = (size_t) Q->ne[3] * Q->ne[1] * Q->ne[2];
    const size_t o_bytes = GGML_PAD(n_rows * (size_t) n_splits * SJQ_D * sizeof(float), 128);
    const size_t need    = sjq_partial_bytes(dst, n_splits);
    const size_t dst_off = GGML_PAD(ggml_nbytes(dst), 128);

    const bool reserved = dst->buffer != nullptr && dst->view_src == nullptr &&
                          ((uintptr_t) dst->data % 128) == 0 &&
                          dst_off + need <= ggml_backend_buffer_get_alloc_size(dst->buffer, dst);
    ggml_cuda_pool_alloc<char> scratch_pool(ctx.pool());
    char * scratch = reserved ? ((char *) dst->data + dst_off) : scratch_pool.alloc(need);

    float  * partial_O    = (float *) scratch;
    float2 * partial_meta = (float2 *) (scratch + o_bytes);

    float scale = 1.0f;
    float logit_softcap = 0.0f;
    memcpy(&scale,         (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_WARN("[Q4_SJQSA_FUSED] engaged (n_q=%lld, hkv=%lld, gqa=%lld, n_splits=%d, rot=%d, type=%s)\n",
            (long long) Q->ne[1], (long long) K->ne[2], (long long) (Q->ne[2] / K->ne[2]),
            n_splits, rot_sj ? 1 : 0, ggml_type_name(K->type));
    }

    cudaStream_t stream = ctx.stream();
    const int n_q = (int) Q->ne[1];

    if (!rot_sj) {
        if (n_q == 1) {
            sjq_launch_case<1, false>(dst, sj_body_ptr, partial_O, partial_meta, n_splits, scale, logit_softcap, stream);
        } else if (n_q == 2) {
            sjq_launch_case<2, false>(dst, sj_body_ptr, partial_O, partial_meta, n_splits, scale, logit_softcap, stream);
        } else if (n_q <= 4) {
            sjq_launch_case<4, false>(dst, sj_body_ptr, partial_O, partial_meta, n_splits, scale, logit_softcap, stream);
        } else {
            sjq_launch_case<8, false>(dst, sj_body_ptr, partial_O, partial_meta, n_splits, scale, logit_softcap, stream);
        }
    } else {
        if (n_q == 1) {
            sjq_launch_case<1, true>(dst, sj_body_ptr, partial_O, partial_meta, n_splits, scale, logit_softcap, stream);
        } else if (n_q == 2) {
            sjq_launch_case<2, true>(dst, sj_body_ptr, partial_O, partial_meta, n_splits, scale, logit_softcap, stream);
        } else if (n_q <= 4) {
            sjq_launch_case<4, true>(dst, sj_body_ptr, partial_O, partial_meta, n_splits, scale, logit_softcap, stream);
        } else {
            sjq_launch_case<8, true>(dst, sj_body_ptr, partial_O, partial_meta, n_splits, scale, logit_softcap, stream);
        }
    }

    const dim3 merge_grid((unsigned) Q->ne[1], (unsigned) Q->ne[2], (unsigned) Q->ne[3]);
    const size_t merge_smem = (size_t) n_splits * sizeof(float2);
    if (rot_sj) {
        q4_sjqsa_fused_merge_kernel<true><<<merge_grid, SJQ_D, merge_smem, stream>>>(
            partial_O, partial_meta, sinks ? (const float *) sinks->data : nullptr, (float *) dst->data, n_splits);
    } else {
        q4_sjqsa_fused_merge_kernel<false><<<merge_grid, SJQ_D, merge_smem, stream>>>(
            partial_O, partial_meta, sinks ? (const float *) sinks->data : nullptr, (float *) dst->data, n_splits);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
