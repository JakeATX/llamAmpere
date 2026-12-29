// Ampere (sm_86) CUDA trellis encoder for GGML_TYPE_AIF175_U2 (1.78125 bpw, pair34-l16-magic2-row512-v1).
//
// Design:
//   1. k_aif175_prep_blocks: 1 CTA (256 threads) per 16x512 block. Validates finiteness, runs two 256-pt
//      sign-flipped FWHTs in SMEM, computes FP64 RMS -> FP16 row scales, writes the 32-byte scale header,
//      and scatters normalized tile targets [64 x 128] + per-row metrics [16].
//   2. k_aif175_viterbi_tiles: persistent grid (2 CTAs/SM, 256 threads/CTA, 48.0 KiB SMEM exact) fusing
//      state-emission and predecessor-minimization across ping-pong SMEM arrays:
//        s_best_even[8192] (32 KiB, width=3)  <->  s_best_odd[4096] (16 KiB, width=4)
//      Zero global memory traffic for the 65,536-state cost vector; single-instruction dp4a.u32.u32 level
//      decode; coalesced 4-bit nibble-packed traceback (~256 KiB/CTA); circular boundary closure (Pass 1
//      offset=31 unconstrained -> boundary=path[63], Pass 2 offset=0 closed) matching ggml-aif175-trellis.h.

#include "amp_aif175.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace amp {
namespace {

static constexpr uint32_t kMul1  = AIF175_MUL;
static constexpr uint32_t kMul2  = (uint32_t) ((uint64_t) AIF175_MUL * (uint64_t) AIF175_MUL);
static constexpr size_t   kTraceStridePerStep = 4096u; // 8192 nibbles packed 2/byte = 4096 B max per step
static constexpr size_t   kTraceBytesPerCta   = 64u * kTraceStridePerStep; // 256 KiB per CTA

__constant__ static uint32_t c_aif175_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

static __device__ __forceinline__ bool dev_sign_neg(int i) {
    return ((c_aif175_sign_bits[i >> 5] >> (i & 31)) & 1u) != 0u;
}

static __device__ __forceinline__ int dev_level_from_prod(uint32_t v) {
    uint32_t sum2;
#if __CUDA_ARCH__ >= 610
    asm("dp4a.u32.u32 %0, %1, 0x01010101, 2;" : "=r"(sum2) : "r"(v));
#else
    const uint32_t pairs = (v & 0x00ff00ffu) + ((v >> 8) & 0x00ff00ffu);
    sum2 = ((pairs & 0xffffu) + (pairs >> 16)) + 2u;
#endif
    return (int) (sum2 >> 2) - 128;
}

static __device__ __forceinline__ float dev_pair_emit(
        uint32_t v1, uint32_t v2, float t0, float t1, float m) {
    const int l0 = dev_level_from_prod(v1);
    const int l1 = dev_level_from_prod(v2);
    const float d0 = __fsub_rn((float) l0, t0);
    const float d1 = __fsub_rn((float) l1, t1);
    const float e0 = __fmul_rn(__fmul_rn(d0, d0), m);
    const float e1 = __fmul_rn(__fmul_rn(d1, d1), m);
    return __fadd_rn(e0, e1);
}

// Compute exact host level_rms matching aif175_level_map in ggml-aif175-trellis.h.
static double host_aif175_level_rms() {
    static const double rms = []() {
        double sq = 0.0;
        for (int s = 0; s < 65536; ++s) {
            const int lvl = aif175_level_state((uint32_t) s, AIF175_MUL);
            sq += (double) lvl * (double) lvl;
        }
        return std::sqrt(sq / 65536.0);
    }();
    return rms;
}

// Kernel 1: preprocess each 16x512 block (1 CTA of 256 threads per block).
static __global__ void __launch_bounds__(256) k_aif175_prep_blocks(
        const float * __restrict__ d_W,
        int64_t K,
        int64_t blocks_per_slab,
        int64_t total_blocks,
        double  level_rms,
        float * __restrict__ d_targets,    // [total_blocks, 64, 128]
        float * __restrict__ d_metrics,    // [total_blocks, 16]
        uint8_t * __restrict__ d_active,   // [total_blocks]
        uint8_t * __restrict__ d_out,      // [total_blocks, AIF175_BLOCK_BYTES]
        int * __restrict__ d_bad_flag) {
    const int64_t bidx = (int64_t) blockIdx.x;
    if (bidx >= total_blocks) return;

    const int tid      = (int) threadIdx.x; // 0..255
    const int half_id  = tid >> 7;          // 0 or 1
    const int half_off = half_id * 256;
    const int lane     = tid & 127;         // 0..127

    const int64_t slab       = bidx / blocks_per_slab;
    const int64_t blk_in_s   = bidx % blocks_per_slab;
    uint8_t *     dst_block  = d_out + bidx * AIF175_BLOCK_BYTES;
    float *       tgt_block  = d_targets + bidx * (64 * 128);
    float *       met_block  = d_metrics + bidx * 16;

    __shared__ float  s_row[512];
    __shared__ double s_sum[256];
    __shared__ float  s_scales[16];
    __shared__ int    s_nonzero;
    __shared__ int    s_bad;

    if (tid == 0) s_bad = 0;
    __syncthreads();

    for (int r = 0; r < 16; ++r) {
        const float * src_row = d_W + (slab * 16 + r) * K + blk_in_s * 512;
        const float raw0 = src_row[tid];
        const float raw1 = src_row[tid + 256];

        if (tid == 0) s_nonzero = 0;
        __syncthreads();

        if (!isfinite(raw0) || !isfinite(raw1)) {
            atomicExch(&s_bad, 1);
        }
        if (raw0 != 0.0f || raw1 != 0.0f) {
            atomicExch(&s_nonzero, 1);
        }
        __syncthreads();

        if (s_bad) {
            if (tid == 0) atomicExch(d_bad_flag, 1);
            return;
        }

        if (!s_nonzero) {
            if (tid == 0) {
                s_scales[r]      = 0.0f;
                dst_block[2 * r]     = 0u;
                dst_block[2 * r + 1] = 0u;
            }
            // Zero target slots for this row across all 64 tiles.
            const int t0 = tid >> 3;
            const int k0 = tid & 7;
            tgt_block[t0 * 128 + r * 8 + k0]        = 0.0f;
            tgt_block[(t0 + 32) * 128 + r * 8 + k0] = 0.0f;
            __syncthreads();
            continue;
        }

        const float sgn = dev_sign_neg(tid) ? -1.0f : 1.0f;
        s_row[tid]       = raw0 * sgn;
        s_row[tid + 256] = raw1 * sgn;
        __syncthreads();

        // Exact 256-pt FWHT on both 256-element halves in parallel (matches ai4_fwht256).
        #pragma unroll
        for (int h = 1; h < 256; h <<= 1) {
            const int grp = lane / h;
            const int off = lane % h;
            const int j   = half_off + grp * (2 * h) + off;
            const float a = s_row[j];
            const float b = s_row[j + h];
            s_row[j]     = __fadd_rn(a, b);
            s_row[j + h] = __fsub_rn(a, b);
            __syncthreads();
        }

        const float v0 = __fmul_rn(s_row[tid],       0.0625f);
        const float v1 = __fmul_rn(s_row[tid + 256], 0.0625f);
        if (!isfinite(v0) || !isfinite(v1)) {
            atomicExch(&s_bad, 1);
        }
        s_sum[tid] = (double) v0 * (double) v0 + (double) v1 * (double) v1;
        __syncthreads();

        if (s_bad) {
            if (tid == 0) atomicExch(d_bad_flag, 1);
            return;
        }

        // Exact FP64 tree reduction over 256 partial sums.
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                s_sum[tid] += s_sum[tid + stride];
            }
            __syncthreads();
        }

        if (tid == 0) {
            const float    sc_raw = (float) (sqrt(s_sum[0] / 512.0) / level_rms);
            const uint16_t h16    = __half_as_ushort(__float2half_rn(sc_raw));
            const float    sc     = __half2float(__ushort_as_half(h16));
            if (!isfinite(sc)) {
                s_bad = 1;
                atomicExch(d_bad_flag, 1);
            }
            s_scales[r]          = sc;
            dst_block[2 * r]     = (uint8_t) (h16 & 0xffu);
            dst_block[2 * r + 1] = (uint8_t) (h16 >> 8);
        }
        __syncthreads();
        if (s_bad) return;

        const float sc = s_scales[r];
        const int   t0 = tid >> 3;
        const int   k0 = tid & 7;
        tgt_block[t0 * 128 + r * 8 + k0]        = (sc != 0.0f) ? __fdiv_rn(v0, sc) : 0.0f;
        tgt_block[(t0 + 32) * 128 + r * 8 + k0] = (sc != 0.0f) ? __fdiv_rn(v1, sc) : 0.0f;
        __syncthreads();
    }

    // Compute top scale and per-row metrics; zero payload bytes if block is all-zero.
    if (tid == 0) {
        float top = 0.0f;
        for (int r = 0; r < 16; ++r) {
            if (s_scales[r] > top) top = s_scales[r];
        }
        if (top == 0.0f) {
            d_active[bidx] = 0u;
            for (int r = 0; r < 16; ++r) met_block[r] = 0.0f;
        } else {
            d_active[bidx] = 1u;
            for (int r = 0; r < 16; ++r) {
                const float ratio = __fdiv_rn(s_scales[r], top);
                met_block[r] = __fmul_rn(ratio, ratio);
            }
        }
    }
    __syncthreads();

    if (d_active[bidx] == 0u) {
        // Zero 1792 tile payload bytes (256 threads x 7 bytes = 1792 bytes exact).
        uint8_t * pay = dst_block + 32;
        #pragma unroll
        for (int j = 0; j < 7; ++j) {
            pay[tid + j * 256] = 0u;
        }
    }
}

// Fused Viterbi forward step for even pair p (w_cur=3, w_nxt=4): reads s_best_even[8192], writes s_best_odd[4096].
static __device__ __forceinline__ void dev_step_even(
        const float * __restrict__ s_best_even,
        float * __restrict__ s_best_odd,
        uint8_t * __restrict__ trace_row,
        float t0, float t1, float m,
        int tid) {
    const bool zero_err = (t0 == 0.0f && t1 == 0.0f && m == 0.0f);
    constexpr uint32_t dv1 = 4096u * kMul1;
    constexpr uint32_t dv2 = 4096u * kMul2;

    for (int tail = tid; tail < 4096; tail += 256) {
        const int base_prior = tail >> 3; // 0..511
        float    best_val  = INFINITY;
        uint32_t best_head = 0u;

        if (zero_err) {
            #pragma unroll
            for (int head = 0; head < 16; ++head) {
                const float val = __fadd_rn(s_best_even[(head << 9) | base_prior], 0.0f);
                if (val < best_val) {
                    best_val  = val;
                    best_head = (uint32_t) head;
                }
            }
        } else {
            uint32_t v1 = (uint32_t) tail * kMul1;
            uint32_t v2 = (uint32_t) tail * kMul2;
            #pragma unroll
            for (int head = 0; head < 16; ++head) {
                const float prior = s_best_even[(head << 9) | base_prior];
                const float emit  = dev_pair_emit(v1, v2, t0, t1, m);
                const float val   = __fadd_rn(prior, emit);
                if (val < best_val) {
                    best_val  = val;
                    best_head = (uint32_t) head;
                }
                v1 += dv1;
                v2 += dv2;
            }
        }

        s_best_odd[tail] = best_val;
        const uint32_t other = __shfl_xor_sync(0xffffffffu, best_head, 1);
        if ((tid & 1) == 0) {
            trace_row[tail >> 1] = (uint8_t) ((best_head & 0xFu) | ((other & 0xFu) << 4));
        }
    }
}

// Fused Viterbi forward step for odd pair p (w_cur=4, w_nxt=3): reads s_best_odd[4096], writes s_best_even[8192].
static __device__ __forceinline__ void dev_step_odd(
        const float * __restrict__ s_best_odd,
        float * __restrict__ s_best_even,
        uint8_t * __restrict__ trace_row,
        float t0, float t1, float m,
        int tid) {
    const bool zero_err = (t0 == 0.0f && t1 == 0.0f && m == 0.0f);
    constexpr uint32_t dv1 = 8192u * kMul1;
    constexpr uint32_t dv2 = 8192u * kMul2;

    for (int tail = tid; tail < 8192; tail += 256) {
        const int base_prior = tail >> 4; // 0..511
        float    best_val  = INFINITY;
        uint32_t best_head = 0u;

        if (zero_err) {
            #pragma unroll
            for (int head = 0; head < 8; ++head) {
                const float val = __fadd_rn(s_best_odd[(head << 9) | base_prior], 0.0f);
                if (val < best_val) {
                    best_val  = val;
                    best_head = (uint32_t) head;
                }
            }
        } else {
            uint32_t v1 = (uint32_t) tail * kMul1;
            uint32_t v2 = (uint32_t) tail * kMul2;
            #pragma unroll
            for (int head = 0; head < 8; ++head) {
                const float prior = s_best_odd[(head << 9) | base_prior];
                const float emit  = dev_pair_emit(v1, v2, t0, t1, m);
                const float val   = __fadd_rn(prior, emit);
                if (val < best_val) {
                    best_val  = val;
                    best_head = (uint32_t) head;
                }
                v1 += dv1;
                v2 += dv2;
            }
        }

        s_best_even[tail] = best_val;
        const uint32_t other = __shfl_xor_sync(0xffffffffu, best_head, 1);
        if ((tid & 1) == 0) {
            trace_row[tail >> 1] = (uint8_t) ((best_head & 0xFu) | ((other & 0xFu) << 4));
        }
    }
}

// Kernel 2: persistent-CTA fused SMEM Viterbi over all active tiles (48.0 KiB SMEM exact -> 2 CTAs/SM on sm_86).
static __global__ void __launch_bounds__(256, 2) k_aif175_viterbi_tiles(
        const float * __restrict__ d_targets,   // [total_blocks, 64, 128]
        const float * __restrict__ d_metrics,   // [total_blocks, 16]
        const uint8_t * __restrict__ d_active,  // [total_blocks]
        int64_t total_tiles,
        uint8_t * __restrict__ d_trace,         // [gridDim.x, kTraceBytesPerCta]
        uint8_t * __restrict__ d_out,           // [total_blocks, AIF175_BLOCK_BYTES]
        int * __restrict__ d_bad_flag) {
    __shared__ float s_best_even[8192]; // 32 KiB
    __shared__ float s_best_odd[4096];  // 16 KiB -> total 48.0 KiB exact!

    const int tid = (int) threadIdx.x;
    uint8_t * trace_cta = d_trace + (size_t) blockIdx.x * kTraceBytesPerCta;

    for (int64_t tile_idx = (int64_t) blockIdx.x; tile_idx < total_tiles; tile_idx += (int64_t) gridDim.x) {
        const int64_t bidx         = tile_idx >> 6; // tile_idx / 64
        const int     tile_in_blk  = (int) (tile_idx & 63);
        if (d_active[bidx] == 0u) continue;

        const float * tgt = d_targets + tile_idx * 128;
        const float * met = d_metrics + bidx * 16;

        // =====================================================================
        // Pass 1: offset = 31, boundary = -1 (unconstrained start & end) -> path[63]
        // =====================================================================
        // p_0 = 31 (odd -> w_0 = 4, tails_0 = 4096 -> s_best_odd).
        for (int idx = tid; idx < 4096; idx += 256) {
            s_best_odd[idx] = 0.0f;
        }
        __syncthreads();

        for (int i = 0; i < 63; ++i) {
            const int   p  = (i + 31) & 63;
            const float t0 = tgt[2 * p];
            const float t1 = tgt[2 * p + 1];
            const float m  = met[p >> 2];
            uint8_t *   tr = trace_cta + (size_t) (i + 1) * kTraceStridePerStep;
            if ((p & 1) == 0) {
                dev_step_even(s_best_even, s_best_odd, tr, t0, t1, m, tid);
            } else {
                dev_step_odd(s_best_odd, s_best_even, tr, t0, t1, m, tid);
            }
            __syncthreads();
        }

        // Step i = 63: p_63 = (63 + 31) & 63 = 30 (even -> w_63 = 3, reads s_best_even[8192]).
        {
            const float t0       = tgt[60];
            const float t1       = tgt[61];
            const float m        = met[30 >> 2];
            const bool  zero_err = (t0 == 0.0f && t1 == 0.0f && m == 0.0f);
            float    loc_min = INFINITY;
            uint32_t loc_s   = 0u;

            for (uint32_t s = (uint32_t) tid; s < 65536u; s += 256u) {
                const float prior = s_best_even[s >> 3];
                const float emit  = zero_err ? 0.0f : dev_pair_emit(s * kMul1, s * kMul2, t0, t1, m);
                const float val   = __fadd_rn(prior, emit);
                if (val < loc_min) {
                    loc_min = val;
                    loc_s   = s;
                }
            }

            // Reuse dead s_best_odd[0..511] for 256-thread argmin reduction (tie-break: smallest s).
            s_best_odd[tid]       = loc_min;
            s_best_odd[tid + 256] = __uint_as_float(loc_s);
            __syncthreads();

            for (int stride = 128; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    const float    va = s_best_odd[tid];
                    const float    vb = s_best_odd[tid + stride];
                    const uint32_t sa = __float_as_uint(s_best_odd[tid + 256]);
                    const uint32_t sb = __float_as_uint(s_best_odd[tid + stride + 256]);
                    if (vb < va || (vb == va && sb < sa)) {
                        s_best_odd[tid]       = vb;
                        s_best_odd[tid + 256] = __uint_as_float(sb);
                    }
                }
                __syncthreads();
            }

            if (tid == 0) {
                const float best_cost = s_best_odd[0];
                if (!isfinite(best_cost)) {
                    atomicExch(d_bad_flag, 1);
                    s_best_odd[0] = __int_as_float(-1);
                } else {
                    int state = (int) __float_as_uint(s_best_odd[256]);
                    // Trace back from i = 63 (p=30) to i = 32 (p=63) to extract boundary = path[63].
                    for (int i = 63; i > 32; --i) {
                        const int     p    = (i + 31) & 63;
                        const int     w    = 3 + (p & 1);
                        const int     tail = state >> w;
                        const uint8_t byte = trace_cta[(size_t) i * kTraceStridePerStep + (tail >> 1)];
                        const int     head = (tail & 1) ? (byte >> 4) : (byte & 0xF);
                        state = tail | (head << (16 - w));
                    }
                    s_best_odd[0] = __int_as_float(state);
                }
            }
            __syncthreads();
        }

        const int boundary = __float_as_int(s_best_odd[0]);
        if (boundary < 0) continue;

        // =====================================================================
        // Pass 2: offset = 0, boundary = path[63] (closed circular trellis)
        // =====================================================================
        // p_0 = 0 (even -> w_0 = 3, tails_0 = 8192 -> s_best_even).
        {
            const int b_tail = boundary & 8191;
            for (int idx = tid; idx < 8192; idx += 256) {
                s_best_even[idx] = (idx == b_tail) ? 0.0f : INFINITY;
            }
        }
        __syncthreads();

        for (int i = 0; i < 63; ++i) {
            const float t0 = tgt[2 * i];
            const float t1 = tgt[2 * i + 1];
            const float m  = met[i >> 2];
            uint8_t *   tr = trace_cta + (size_t) (i + 1) * kTraceStridePerStep;
            if ((i & 1) == 0) {
                dev_step_even(s_best_even, s_best_odd, tr, t0, t1, m, tid);
            } else {
                dev_step_odd(s_best_odd, s_best_even, tr, t0, t1, m, tid);
            }
            __syncthreads();
        }

        // Step i = 63: p_63 = 63 (odd -> w_63 = 4, reads s_best_odd[4096]), fixed terminal state = boundary.
        if (tid == 0) {
            const float t0       = tgt[126];
            const float t1       = tgt[127];
            const float m        = met[15];
            const bool  zero_err = (t0 == 0.0f && t1 == 0.0f && m == 0.0f);
            const float prior    = s_best_odd[boundary >> 4];
            const float emit     = zero_err ? 0.0f : dev_pair_emit((uint32_t) boundary * kMul1, (uint32_t) boundary * kMul2, t0, t1, m);
            const float final_c  = __fadd_rn(prior, emit);

            if (!isfinite(final_c)) {
                atomicExch(d_bad_flag, 1);
            } else {
                uint16_t path[64];
                int state = boundary;
                for (int i = 63; i >= 0; --i) {
                    path[i] = (uint16_t) state;
                    if (i > 0) {
                        const int     w    = 3 + (i & 1);
                        const int     tail = state >> w;
                        const uint8_t byte = trace_cta[(size_t) i * kTraceStridePerStep + (tail >> 1)];
                        const int     head = (tail & 1) ? (byte >> 4) : (byte & 0xF);
                        state = tail | (head << (16 - w));
                    }
                }
                bool ok = ((state >> 3) == (boundary & 8191));
                uint32_t words[7] = { 0, 0, 0, 0, 0, 0, 0 };
                int end = 0;
                for (int p = 0; ok && p < 64; p += 2) {
                    const int word = end / 32;
                    const int left = 32 - (end % 32);
                    if ((path[p] >> 3) != (path[(p + 63) & 63] & 8191u) ||
                        (path[p + 1] >> 4) != (path[p] & 4095u)) {
                        ok = false;
                        break;
                    }
                    const uint32_t sym = (((uint32_t) path[p] & 7u) << 4) | ((uint32_t) path[p + 1] & 15u);
                    if (left >= 7) {
                        words[word] |= sym << (left - 7);
                    } else {
                        words[word]     |= sym >> (7 - left);
                        words[word + 1] |= sym << (25 + left);
                    }
                    end += 7;
                }
                if (!ok) {
                    atomicExch(d_bad_flag, 1);
                } else {
                    uint8_t * dst_tile = d_out + bidx * AIF175_BLOCK_BYTES + 32 + tile_in_blk * AIF175_TILE_BYTES;
                    for (int w = 0; w < 7; ++w) {
                        dst_tile[4 * w + 0] = (uint8_t) (words[w] & 0xffu);
                        dst_tile[4 * w + 1] = (uint8_t) ((words[w] >> 8) & 0xffu);
                        dst_tile[4 * w + 2] = (uint8_t) ((words[w] >> 16) & 0xffu);
                        dst_tile[4 * w + 3] = (uint8_t) ((words[w] >> 24) & 0xffu);
                    }
                }
            }
        }
        __syncthreads();
    }
}

} // namespace

bool aif175_cuda_available() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

bool aif175_encode_matrix_cuda(const float * w, int64_t M, int64_t K, uint8_t * out, size_t nbytes,
                               Aif175Stats * stats) {
    if (!w || !out || M <= 0 || K <= 0 || M % 16 != 0 || K % 512 != 0) return false;
    const int64_t n_slabs         = M / 16;
    const int64_t blocks_per_slab = K / 512;
    const size_t  slab_bytes      = (size_t) blocks_per_slab * AIF175_BLOCK_BYTES;
    if (nbytes != (size_t) n_slabs * slab_bytes) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    int sm_count = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sm_count <= 0) {
        sm_count = 32;
    }

    // Chunk slabs so peak device memory stays under ~320 MiB even for 202K x 6656 output heads.
    const size_t  slab_f32_bytes = (size_t) 16 * (size_t) K * sizeof(float);
    const int64_t max_chunk_s    = std::max<int64_t>(1, (int64_t) ((128ULL * 1024ULL * 1024ULL) / std::max<size_t>(1u, slab_f32_bytes)));
    const int64_t chunk_slabs    = std::min(n_slabs, max_chunk_s);
    const int64_t max_blocks     = chunk_slabs * blocks_per_slab;
    const int64_t max_tiles      = max_blocks * 64;
    const int     n_ctas         = (int) std::min<int64_t>(max_tiles, (int64_t) sm_count * 2);

    float *   d_W       = nullptr;
    float *   d_targets = nullptr;
    float *   d_metrics = nullptr;
    uint8_t * d_active  = nullptr;
    uint8_t * d_trace   = nullptr;
    uint8_t * d_out     = nullptr;
    int *     d_bad     = nullptr;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;

    auto cleanup = [&]() {
        if (ev0)       cudaEventDestroy(ev0);
        if (ev1)       cudaEventDestroy(ev1);
        if (d_W)       cudaFree(d_W);
        if (d_targets) cudaFree(d_targets);
        if (d_metrics) cudaFree(d_metrics);
        if (d_active)  cudaFree(d_active);
        if (d_trace)   cudaFree(d_trace);
        if (d_out)     cudaFree(d_out);
        if (d_bad)     cudaFree(d_bad);
    };

    if (cudaMalloc(&d_W,       (size_t) chunk_slabs * slab_f32_bytes)          != cudaSuccess ||
        cudaMalloc(&d_targets, (size_t) max_blocks * 64u * 128u * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_metrics, (size_t) max_blocks * 16u * sizeof(float))      != cudaSuccess ||
        cudaMalloc(&d_active,  (size_t) max_blocks)                            != cudaSuccess ||
        cudaMalloc(&d_trace,   (size_t) n_ctas * kTraceBytesPerCta)            != cudaSuccess ||
        cudaMalloc(&d_out,     (size_t) chunk_slabs * slab_bytes)              != cudaSuccess ||
        cudaMalloc(&d_bad,     sizeof(int))                                    != cudaSuccess ||
        cudaEventCreate(&ev0)                                                  != cudaSuccess ||
        cudaEventCreate(&ev1)                                                  != cudaSuccess) {
        fprintf(stderr, "[amp-aif175-cuda] device allocation failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        cleanup();
        return false;
    }

    const double level_rms = host_aif175_level_rms();
    std::vector<uint8_t> tmp(nbytes);
    double total_gpu_ms = 0.0;

    for (int64_t s0 = 0; s0 < n_slabs; s0 += chunk_slabs) {
        const int64_t cs       = std::min(chunk_slabs, n_slabs - s0);
        const int64_t c_blocks = cs * blocks_per_slab;
        const int64_t c_tiles  = c_blocks * 64;
        const int     c_ctas   = (int) std::min<int64_t>(c_tiles, (int64_t) n_ctas);
        const int     zero_bad = 0;

        if (cudaMemcpy(d_bad, &zero_bad, sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_W, w + (size_t) s0 * 16u * (size_t) K, (size_t) cs * slab_f32_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            fprintf(stderr, "[amp-aif175-cuda] H2D failed: %s\n", cudaGetErrorString(cudaGetLastError()));
            cleanup();
            return false;
        }

        cudaEventRecord(ev0, 0);
        k_aif175_prep_blocks<<<(unsigned int) c_blocks, 256u, 0, 0>>>(
            d_W, K, blocks_per_slab, c_blocks, level_rms, d_targets, d_metrics, d_active, d_out, d_bad);
        k_aif175_viterbi_tiles<<<(unsigned int) c_ctas, 256u, 0, 0>>>(
            d_targets, d_metrics, d_active, c_tiles, d_trace, d_out, d_bad);
        cudaEventRecord(ev1, 0);

        const cudaError_t sync_err = cudaEventSynchronize(ev1);
        if (sync_err != cudaSuccess) {
            fprintf(stderr, "[amp-aif175-cuda] kernel failed: %s\n", cudaGetErrorString(sync_err));
            cleanup();
            return false;
        }

        float chunk_ms = 0.0f;
        cudaEventElapsedTime(&chunk_ms, ev0, ev1);
        total_gpu_ms += (double) chunk_ms;

        int h_bad = 0;
        if (cudaMemcpy(&h_bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess || h_bad != 0) {
            cleanup();
            return false;
        }
        if (cudaMemcpy(tmp.data() + (size_t) s0 * slab_bytes, d_out, (size_t) cs * slab_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            fprintf(stderr, "[amp-aif175-cuda] D2H failed: %s\n", cudaGetErrorString(cudaGetLastError()));
            cleanup();
            return false;
        }
    }

    cleanup();

    Aif175Stats st;
    if (!aif175_verify_matrix_cpu(w, M, K, tmp.data(), nbytes, &st)) {
        return false;
    }
    std::memcpy(out, tmp.data(), nbytes);
    if (stats) {
        *stats            = st;
        stats->elapsed_ms = total_gpu_ms;
        stats->used_cuda  = true;
    }
    return true;
}

} // namespace amp
