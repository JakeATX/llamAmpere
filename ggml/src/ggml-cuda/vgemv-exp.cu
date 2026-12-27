// Grouped Ampere (sm_86+) routed-expert GEMV for IQ4_XS and Q4_K (GGML_CUDA_VGEMV_EXP=1).
// Reuses the single pre-quantized q8_1 activation buffer produced by ggml_cuda_mul_mat_vec_q
// (swizzled for IQ4_XS, plain for Q4_K), avoiding redundant per-CTA quantization, shared memory,
// and block barriers. Each unique expert in the window (T = 1..8, up to 64 routes) is selected
// once via warp-ballot deduplication and its weights are loaded and decoded once for up to 4
// routes per pass (bit-identical arithmetic and summation order to mul_mat_vec_q_moe for all K
// at T >= 2, and to mul_mat_vec_q at T = 1 for K <= 4096 IQ4_XS / K <= 2048 Q4_K).

#include "vgemv-exp.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "ggml-defaults.h"

#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

static std::atomic<int64_t> g_vgemv_exp_launches{0};
static std::atomic<int64_t> g_vgemv_exp_iq4xs_launches{0};
static std::atomic<int64_t> g_vgemv_exp_q4k_launches{0};

static bool vgemv_exp_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_VGEMV_EXP");
        return env != nullptr && atoi(env) != 0;
    }();
    return enabled;
}

static void vgemv_exp_atexit_log() {
    const int64_t total = g_vgemv_exp_launches.load(std::memory_order_relaxed);
    if (total > 0) {
        fprintf(stderr, "[VGEMV] experts: exit total=%lld (iq4_xs=%lld, q4_k=%lld)\n",
                (long long) total,
                (long long) g_vgemv_exp_iq4xs_launches.load(std::memory_order_relaxed),
                (long long) g_vgemv_exp_q4k_launches.load(std::memory_order_relaxed));
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static std::atomic<int64_t> g_vgemv_wide_launches{0};

static bool vgemv_wide_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_Q4_MU_WIDE");
        if (env == nullptr || env[0] == '\0') {
            return true;
        }
        return atoi(env) != 0;
    }();
    return enabled;
}

// Most tokens of a batch that the wide kernel takes, at most 32: it decodes the weights of an expert once per row pass of up to 8 routes, tiles as wide as an
// expert's share of the batch (GGML_CUDA_MMQ_ID_JAVG) do more of them at once and need fewer tokens to be ahead
static int vgemv_wide_max() {
    static const int n = [] {
        const char * env = getenv("GGML_CUDA_VGEMV_WIDE_MAX");
        return env != nullptr && env[0] != '\0' ? atoi(env) : ggml_defaults_legacy() ? 32 : 8;
    }();
    return n;
}

// Non-linear 4-bit codebook bytes from ggml-common.h (kvalues_iq4nl) packed into 4 little-endian words:
//   {-127, -104, -83, -65}, {-49, -35, -22, -10}, {1, 13, 25, 38}, {53, 69, 89, 113}
static constexpr uint32_t VGEMV_IQ4NL_W0 = 0xBFAD9881u;
static constexpr uint32_t VGEMV_IQ4NL_W1 = 0xF6EADDCFu;
static constexpr uint32_t VGEMV_IQ4NL_W2 = 0x26190D01u;
static constexpr uint32_t VGEMV_IQ4NL_W3 = 0x71594535u;

// Interleaved IQ4_XS nibble lookup matching quantize_q8_1's swizzled IQ4_XS activation layout
// (element k stored at byte 2*(k%16) + k/16):
//   .x = {lut(lo0), lut(hi0), lut(lo1), lut(hi1)}
//   .y = {lut(lo2), lut(hi2), lut(lo3), lut(hi3)}
static __device__ __forceinline__ int2 vgemv_iq4nl_interleaved(uint32_t q4) {
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t l0  = __byte_perm(VGEMV_IQ4NL_W0, VGEMV_IQ4NL_W1, q4);
    const uint32_t h0  = __byte_perm(VGEMV_IQ4NL_W2, VGEMV_IQ4NL_W3, q4);
    const uint32_t l1  = __byte_perm(VGEMV_IQ4NL_W0, VGEMV_IQ4NL_W1, q4 >> 16);
    const uint32_t h1  = __byte_perm(VGEMV_IQ4NL_W2, VGEMV_IQ4NL_W3, q4 >> 16);
    return make_int2((int) __byte_perm(l0, h0, sel), (int) __byte_perm(l1, h1, sel >> 16));
}

static __device__ __forceinline__ int vgemv_iq4xs_scale(uint2 hdr, int l8) {
    const uint32_t lo = (hdr.y >> (4 * l8)) & 0xFu;
    const uint32_t hi = (hdr.x >> (16 + 2 * l8)) & 0x3u;
    return (int)(lo | (hi << 4)) - 32;
}

static __device__ __forceinline__ float vgemv_half_lo(uint32_t word) {
    return __half2float(__ushort_as_half((uint16_t)(word & 0xFFFFu)));
}

static __device__ __forceinline__ float2 vgemv_half2_word(uint32_t word) {
    half2 h;
    memcpy(&h, &word, sizeof(h));
    return __half22float2(h);
}

// Warp-ballot route deduplication (zero SMEM, zero __syncthreads):
// computes the 64-bit mask of all routes sharing expert `me = ids[q]`.
template <bool SINGLE_TOKEN>
static __device__ __forceinline__ bool vgemv_ballot_dedup(
        const int32_t * __restrict__ ids,
        int q,
        int routes,
        uint3 n_ids_fd,
        int ids_stride,
        int lane,
        int & me_out,
        uint64_t & mask_out) {
    int me;
    uint64_t mask;
    if (routes <= 32) {
        int e0 = 0;
        if (lane < routes) {
            if constexpr (SINGLE_TOKEN) {
                e0 = ids[lane];
            } else {
                const uint2 tr = fast_div_modulo((uint32_t) lane, n_ids_fd);
                e0 = ids[(int) tr.x * ids_stride + (int) tr.y];
            }
        }
        me   = __shfl_sync(0xFFFFFFFFu, e0, q);
        mask = (uint64_t) __ballot_sync(0xFFFFFFFFu, lane < routes && e0 == me);
    } else {
        const int r0 = lane;
        const int r1 = lane + 32;
        int e0 = 0;
        int e1 = 0;
        if (r0 < routes) {
            const uint2 tr = fast_div_modulo((uint32_t) r0, n_ids_fd);
            e0 = ids[(int) tr.x * ids_stride + (int) tr.y];
        }
        if (r1 < routes) {
            const uint2 tr = fast_div_modulo((uint32_t) r1, n_ids_fd);
            e1 = ids[(int) tr.x * ids_stride + (int) tr.y];
        }
        me   = __shfl_sync(0xFFFFFFFFu, (q < 32) ? e0 : e1, q & 31);
        mask = (uint64_t) __ballot_sync(0xFFFFFFFFu, r0 < routes && e0 == me) |
               ((uint64_t) __ballot_sync(0xFFFFFFFFu, r1 < routes && e1 == me) << 32);
    }

    me_out   = me;
    mask_out = mask;
    return (mask & ((1ULL << q) - 1ULL)) == 0ULL;
}

template <int ROWS_PER_WARP, bool SINGLE_TOKEN>
static __device__ __forceinline__ void vgemv_zero_warp_rows(
        uint64_t mask,
        float * __restrict__ dst,
        int row0,
        int nrows_x,
        uint3 n_ids_fd,
        int stride_channel_dst,
        int stride_col_dst,
        int lane) {
    if (lane < ROWS_PER_WARP && row0 + lane < nrows_x) {
        uint64_t rem = mask;
        while (rem != 0ULL) {
            const int rt = __ffsll((long long) rem) - 1;
            rem &= rem - 1ULL;
            int tok, rk;
            if constexpr (SINGLE_TOKEN) {
                GGML_UNUSED(n_ids_fd);
                tok = 0;
                rk  = rt;
            } else {
                const uint2 tr = fast_div_modulo((uint32_t) rt, n_ids_fd);
                tok = (int) tr.x;
                rk  = (int) tr.y;
            }
            dst[rk * stride_channel_dst + tok * stride_col_dst + row0 + lane] = 0.0f;
        }
    }
}

// ============================================================================
// Kernel 1: IQ4_XS routed experts (fused gate+up+GLU and standalone MUL_MAT_ID)
//   - Zero SMEM, zero __syncthreads()
//   - Each warp covers ROWS_PER_WARP full rows across K (8 lanes/sb -> 4 sbs/iter)
//   - Issues 64-bit uint2 weight loads for up (and gate) before LUT + dp4a
//   - Shares each swizzled q8_1 activation load across up + gate, and decodes
//     each weight word once across COLS routes (1..4)
// ============================================================================
template <bool FUSED_GLU, int COLS>
static __device__ __forceinline__ void vgemv_iq4xs_sb_step(
        const char * __restrict__ row_u,
        const char * __restrict__ row_g,
        const block_q8_1 * __restrict__ vy,
        const int (&y_off)[COLS],
        int kbx,
        int l8,
        float (&acc_u)[COLS],
        float (&acc_g)[COLS]) {
    const char * bu = row_u + (size_t) kbx * 136u;
    const uint2 hu  = __ldg((const uint2 *) bu);
    const uint2 q0u = __ldg((const uint2 *)(bu + 8 + 16 * l8));
    const uint2 q1u = __ldg((const uint2 *)(bu + 8 + 16 * l8 + 8));

    [[maybe_unused]] uint2 hg  = make_uint2(0u, 0u);
    [[maybe_unused]] uint2 q0g = make_uint2(0u, 0u);
    [[maybe_unused]] uint2 q1g = make_uint2(0u, 0u);
    if constexpr (FUSED_GLU) {
        const char * bg = row_g + (size_t) kbx * 136u;
        hg  = __ldg((const uint2 *) bg);
        q0g = __ldg((const uint2 *)(bg + 8 + 16 * l8));
        q1g = __ldg((const uint2 *)(bg + 8 + 16 * l8 + 8));
    } else {
        GGML_UNUSED(row_g);
    }

    const uint32_t wu[4] = { q0u.x, q0u.y, q1u.x, q1u.y };
    [[maybe_unused]] const uint32_t wg[4] = { q0g.x, q0g.y, q1g.x, q1g.y };
    const int yb_off = kbx * 8 + l8;

    int su[COLS];
    [[maybe_unused]] int sg[COLS];
#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        su[c] = 0;
        if constexpr (FUSED_GLU) {
            sg[c] = 0;
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int2 vu = vgemv_iq4nl_interleaved(wu[j]);
        [[maybe_unused]] int2 vg = make_int2(0, 0);
        if constexpr (FUSED_GLU) {
            vg = vgemv_iq4nl_interleaved(wg[j]);
        }
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const int * q8 = (const int *)(vy[y_off[c] + yb_off].qs);
            const int u0 = __ldg(q8 + 2 * j + 0);
            const int u1 = __ldg(q8 + 2 * j + 1);
            su[c] = ggml_cuda_dp4a(vu.x, u0, su[c]);
            su[c] = ggml_cuda_dp4a(vu.y, u1, su[c]);
            if constexpr (FUSED_GLU) {
                sg[c] = ggml_cuda_dp4a(vg.x, u0, sg[c]);
                sg[c] = ggml_cuda_dp4a(vg.y, u1, sg[c]);
            }
        }
    }

    const int   ls_u = vgemv_iq4xs_scale(hu, l8);
    const float du   = vgemv_half_lo(hu.x);
    [[maybe_unused]] const int   ls_g = FUSED_GLU ? vgemv_iq4xs_scale(hg, l8) : 0;
    [[maybe_unused]] const float dg   = FUSED_GLU ? vgemv_half_lo(hg.x) : 0.0f;

#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        const float d8 = __low2float(vy[y_off[c] + yb_off].ds);
        acc_u[c] += (du * d8) * (su[c] * ls_u);
        if constexpr (FUSED_GLU) {
            acc_g[c] += (dg * d8) * (sg[c] * ls_g);
        }
    }
    if constexpr (!FUSED_GLU) {
        GGML_UNUSED(acc_g);
    }
}

template <bool FUSED_GLU, int ROWS_PER_WARP, int COLS>
static __device__ __forceinline__ void vgemv_iq4xs_warp_rows(
        const char * __restrict__ w_up_exp,
        const char * __restrict__ w_gate_exp,
        const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst,
        const int (&y_off)[COLS],
        const int (&dst_off)[COLS],
        int row0,
        int nrows_x,
        int nsb,
        size_t stride_row_bytes,
        ggml_glu_op glu_op,
        float glu_limit,
        int lane) {
    const int kbx0 = lane >> 3; // 0..3
    const int l8   = lane & 7;  // 0..7

#pragma unroll 1
    for (int ri = 0; ri < ROWS_PER_WARP; ++ri) {
        const int row = row0 + ri;
        if (row >= nrows_x) {
            break;
        }
        const char * row_u = w_up_exp + (size_t) row * stride_row_bytes;
        const char * row_g = FUSED_GLU ? (w_gate_exp + (size_t) row * stride_row_bytes) : nullptr;

        float acc_u[COLS];
        float acc_g[COLS];
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            acc_u[c] = 0.0f;
            acc_g[c] = 0.0f;
        }

        if constexpr (COLS == 1) {
            if (nsb == 8) {
#pragma unroll
                for (int it = 0; it < 2; ++it) {
                    vgemv_iq4xs_sb_step<FUSED_GLU, 1>(row_u, row_g, vy, y_off, kbx0 + it * 4, l8, acc_u, acc_g);
                }
            } else {
                for (int kbx = kbx0; kbx < nsb; kbx += 4) {
                    vgemv_iq4xs_sb_step<FUSED_GLU, 1>(row_u, row_g, vy, y_off, kbx, l8, acc_u, acc_g);
                }
            }
        } else {
            for (int kbx = kbx0; kbx < nsb; kbx += 4) {
                vgemv_iq4xs_sb_step<FUSED_GLU, COLS>(row_u, row_g, vy, y_off, kbx, l8, acc_u, acc_g);
            }
        }

#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const float ru = warp_reduce_sum<32>(acc_u[c]);
            [[maybe_unused]] const float rg = FUSED_GLU ? warp_reduce_sum<32>(acc_g[c]) : 0.0f;
            if (lane == 0) {
                dst[dst_off[c] + row] = FUSED_GLU ? ggml_cuda_op_glu_single(glu_op, rg, ru, glu_limit) : ru;
            }
        }
    }

    if constexpr (!FUSED_GLU) {
        GGML_UNUSED_VARS(glu_op, glu_limit);
    }
}

template <bool FUSED_GLU, int NWARPS, int ROWS_PER_WARP, int MAX_GROUP>
__launch_bounds__(NWARPS * 32, (NWARPS == 2) ? 12 : 6)
static __global__ void vgemv_exp_iq4xs_kernel(
        const char * __restrict__ vx_up,
        const char * __restrict__ vx_gate,
        const block_q8_1 * __restrict__ vy,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const int nsb,
        const int nrows_x,
        const int n_ids,
        const int n_tokens,
        const uint3 n_ids_fd,
        const uint3 nchannels_y_fd,
        const int ids_stride,
        const size_t stride_row_bytes,
        const size_t stride_exp_bytes,
        const int stride_channel_y,
        const int stride_col_y,
        const int stride_channel_dst,
        const int stride_col_dst,
        const ggml_glu_op glu_op,
        const float glu_limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const int lane   = (int) threadIdx.x;
    const int warp   = (int) threadIdx.y;
    const int row0   = ((int) blockIdx.x * NWARPS + warp) * ROWS_PER_WARP;
    const int q      = (int) blockIdx.y;
    const int routes = n_ids * n_tokens;

    int me;
    uint64_t mask;
    if (!vgemv_ballot_dedup<MAX_GROUP == 1>(ids, q, routes, n_ids_fd, ids_stride, lane, me, mask)) {
        return;
    }
    if (row0 >= nrows_x) {
        return;
    }
    if (me < 0) {
        vgemv_zero_warp_rows<ROWS_PER_WARP, MAX_GROUP == 1>(
                mask, dst, row0, nrows_x, n_ids_fd, stride_channel_dst, stride_col_dst, lane);
        return;
    }

    const char * w_up_exp   = vx_up + (size_t) me * stride_exp_bytes;
    const char * w_gate_exp = FUSED_GLU ? (vx_gate + (size_t) me * stride_exp_bytes) : nullptr;

    uint64_t left = mask;
    while (left != 0ULL) {
        int y_off[MAX_GROUP];
        int dst_off[MAX_GROUP];
        int m = 0;
#pragma unroll
        for (int c = 0; c < MAX_GROUP; ++c) {
            if (left != 0ULL) {
                const int rt = __ffsll((long long) left) - 1;
                left &= left - 1ULL;
                int tok, rk;
                if constexpr (MAX_GROUP == 1) {
                    tok = 0;
                    rk  = rt;
                } else {
                    const uint2 tr = fast_div_modulo((uint32_t) rt, n_ids_fd);
                    tok = (int) tr.x;
                    rk  = (int) tr.y;
                }
                const int ch = (int) fastmodulo((uint32_t) rk, nchannels_y_fd);
                y_off[c]   = tok * stride_col_y + ch * stride_channel_y;
                dst_off[c] = tok * stride_col_dst + rk * stride_channel_dst;
                ++m;
            } else {
                y_off[c]   = 0;
                dst_off[c] = 0;
            }
        }

        if constexpr (MAX_GROUP == 1) {
            GGML_UNUSED(m);
            const int y1[1] = { y_off[0] };
            const int d1[1] = { dst_off[0] };
            vgemv_iq4xs_warp_rows<FUSED_GLU, ROWS_PER_WARP, 1>(
                    w_up_exp, w_gate_exp, vy, dst, y1, d1,
                    row0, nrows_x, nsb, stride_row_bytes, glu_op, glu_limit, lane);
        } else {
            if (m == 1) {
                const int y1[1] = { y_off[0] };
                const int d1[1] = { dst_off[0] };
                vgemv_iq4xs_warp_rows<FUSED_GLU, ROWS_PER_WARP, 1>(
                        w_up_exp, w_gate_exp, vy, dst, y1, d1,
                        row0, nrows_x, nsb, stride_row_bytes, glu_op, glu_limit, lane);
            } else if (m == 2) {
                const int y2[2] = { y_off[0], y_off[1] };
                const int d2[2] = { dst_off[0], dst_off[1] };
                vgemv_iq4xs_warp_rows<FUSED_GLU, ROWS_PER_WARP, 2>(
                        w_up_exp, w_gate_exp, vy, dst, y2, d2,
                        row0, nrows_x, nsb, stride_row_bytes, glu_op, glu_limit, lane);
            } else if (m == 3) {
                const int y3[3] = { y_off[0], y_off[1], y_off[2] };
                const int d3[3] = { dst_off[0], dst_off[1], dst_off[2] };
                vgemv_iq4xs_warp_rows<FUSED_GLU, ROWS_PER_WARP, 3>(
                        w_up_exp, w_gate_exp, vy, dst, y3, d3,
                        row0, nrows_x, nsb, stride_row_bytes, glu_op, glu_limit, lane);
            } else {
                vgemv_iq4xs_warp_rows<FUSED_GLU, ROWS_PER_WARP, MAX_GROUP>(
                        w_up_exp, w_gate_exp, vy, dst, y_off, dst_off,
                        row0, nrows_x, nsb, stride_row_bytes, glu_op, glu_limit, lane);
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx_up, vx_gate, vy, ids, dst, nsb, nrows_x, n_ids, n_tokens,
                     n_ids_fd, nchannels_y_fd, ids_stride, stride_row_bytes, stride_exp_bytes,
                     stride_channel_y, stride_col_y, stride_channel_dst, stride_col_dst, glu_op, glu_limit);
    NO_DEVICE_CODE;
#endif
}

// ============================================================================
// Kernel 2: Q4_K routed experts (down projection and general MUL_MAT_ID)
//   - Zero SMEM, zero __syncthreads()
//   - 16 lanes/super-block -> 2 super-blocks/warp-iter (K = 512 completes in 1 iter!)
//   - Fast path (!FUSED_GLU && nsb == 2): hoists d8 and weight-independent dot2
//     (and q8_1 quants for COLS <= 2) across all ROWS_PER_WARP rows, and issues
//     16-byte LDG.E.128 header + qs loads for 2 rows simultaneously before dp4a.
// ============================================================================
static __device__ __forceinline__ void vgemv_q4k_unpack_scales(
        uint4 hdr, int jm, uint32_t hi_mask, int & sc0, int & sc1, int & mn0, int & mn1) {
    const uint32_t s0 = (jm == 0) ? (hdr.y & 0xFFFFu) : (hdr.y >> 16);
    const uint32_t s2 = (jm == 0) ? (hdr.z & 0xFFFFu) : (hdr.z >> 16);
    const uint32_t s4 = (jm == 0) ? (hdr.w & 0xFFFFu) : (hdr.w >> 16);

    const uint32_t aux0 = ((s0 & 0x3F3Fu) & ~hi_mask) | (((s4 & 0x0F0Fu) | ((s0 & 0xC0C0u) >> 2)) & hi_mask);
    const uint32_t aux1 = ((s2 & 0x3F3Fu) & ~hi_mask) | ((((s4 >> 4) & 0x0F0Fu) | ((s2 & 0xC0C0u) >> 2)) & hi_mask);

    sc0 = (int)(aux0 & 0xFFu);
    sc1 = (int)((aux0 >> 8) & 0xFFu);
    mn0 = (int)(aux1 & 0xFFu);
    mn1 = (int)((aux1 >> 8) & 0xFFu);
}

template <int COLS>
static __device__ __forceinline__ void vgemv_q4k_finish_row_nsb2(
        uint4 hdr,
        int v0,
        int v1,
        int jm,
        uint32_t hi_mask,
        const block_q8_1 * __restrict__ vy,
        const int (&y_off)[COLS],
        int yb_off,
        int sub,
        const float (&d8_0)[COLS],
        const float (&d8_1)[COLS],
        const int (&dot2_0)[COLS],
        const int (&dot2_1)[COLS],
        const int (&u0_c)[COLS <= 2 ? COLS : 1],
        const int (&u1_c)[COLS <= 2 ? COLS : 1],
        const int (&u2_c)[COLS <= 2 ? COLS : 1],
        const int (&u3_c)[COLS <= 2 ? COLS : 1],
        float * __restrict__ dst,
        const int (&dst_off)[COLS],
        int row,
        int lane) {
    int sc0, sc1, mn0, mn1;
    vgemv_q4k_unpack_scales(hdr, jm, hi_mask, sc0, sc1, mn0, mn1);
    const float2 dmf = vgemv_half2_word(hdr.x);

    const int v0_lo = v0 & 0x0F0F0F0F;
    const int v1_lo = v1 & 0x0F0F0F0F;
    const int v0_hi = (v0 >> 4) & 0x0F0F0F0F;
    const int v1_hi = (v1 >> 4) & 0x0F0F0F0F;

#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        int a0, a1, a2, a3;
        if constexpr (COLS <= 2) {
            GGML_UNUSED_VARS(vy, y_off, yb_off, sub);
            a0 = u0_c[c];
            a1 = u1_c[c];
            a2 = u2_c[c];
            a3 = u3_c[c];
        } else {
            GGML_UNUSED_VARS(u0_c, u1_c, u2_c, u3_c);
            const block_q8_1 * bq8_0 = vy + y_off[c] + yb_off;
            const block_q8_1 * bq8_1 = bq8_0 + 1;
            const int * q8_0 = (const int *) bq8_0->qs + sub;
            const int * q8_1 = (const int *) bq8_1->qs + sub;
            a0 = __ldg(q8_0 + 0);
            a1 = __ldg(q8_0 + 4);
            a2 = __ldg(q8_1 + 0);
            a3 = __ldg(q8_1 + 4);
        }

        const int dot1_0 = ggml_cuda_dp4a(v1_lo, a1, ggml_cuda_dp4a(v0_lo, a0, 0));
        const int dot1_1 = ggml_cuda_dp4a(v1_hi, a3, ggml_cuda_dp4a(v0_hi, a2, 0));

        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
        sumf_d += d8_0[c] * (dot1_0 * sc0);
        sumf_m += d8_0[c] * (dot2_0[c] * mn0);
        sumf_d += d8_1[c] * (dot1_1 * sc1);
        sumf_m += d8_1[c] * (dot2_1[c] * mn1);

        const float dot = warp_reduce_sum<32>(dmf.x * sumf_d - dmf.y * sumf_m);
        if (lane == 0) {
            dst[dst_off[c] + row] = dot;
        }
    }
}

template <int COLS>
static __device__ __forceinline__ void vgemv_q4k_sb_step_one(
        const char * __restrict__ blk_ptr,
        const block_q8_1 * __restrict__ vy,
        const int (&y_off)[COLS],
        int yb_off,
        int j,
        int sub,
        int jm,
        uint32_t hi_mask,
        float (&acc)[COLS]) {
    const uint4 hdr = __ldg((const uint4 *) blk_ptr);
    const int * q4  = (const int *)(blk_ptr + 16 + 32 * j + 4 * sub);
    const int   v0  = __ldg(q4 + 0);
    const int   v1  = __ldg(q4 + 4);

    int sc0, sc1, mn0, mn1;
    vgemv_q4k_unpack_scales(hdr, jm, hi_mask, sc0, sc1, mn0, mn1);
    const float2 dmf = vgemv_half2_word(hdr.x);

    const int v0_lo = v0 & 0x0F0F0F0F;
    const int v1_lo = v1 & 0x0F0F0F0F;
    const int v0_hi = (v0 >> 4) & 0x0F0F0F0F;
    const int v1_hi = (v1 >> 4) & 0x0F0F0F0F;

#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        const block_q8_1 * bq8_0 = vy + y_off[c] + yb_off;
        const block_q8_1 * bq8_1 = bq8_0 + 1;
        const float d8_0 = __low2float(bq8_0->ds);
        const float d8_1 = __low2float(bq8_1->ds);
        const int * q8_0 = (const int *) bq8_0->qs + sub;
        const int * q8_1 = (const int *) bq8_1->qs + sub;
        const int a0 = __ldg(q8_0 + 0);
        const int a1 = __ldg(q8_0 + 4);
        const int a2 = __ldg(q8_1 + 0);
        const int a3 = __ldg(q8_1 + 4);

        const int dot1_0 = ggml_cuda_dp4a(v1_lo, a1, ggml_cuda_dp4a(v0_lo, a0, 0));
        const int dot2_0 = ggml_cuda_dp4a(0x01010101, a1, ggml_cuda_dp4a(0x01010101, a0, 0));
        const int dot1_1 = ggml_cuda_dp4a(v1_hi, a3, ggml_cuda_dp4a(v0_hi, a2, 0));
        const int dot2_1 = ggml_cuda_dp4a(0x01010101, a3, ggml_cuda_dp4a(0x01010101, a2, 0));

        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
        sumf_d += d8_0 * (dot1_0 * sc0);
        sumf_m += d8_0 * (dot2_0 * mn0);
        sumf_d += d8_1 * (dot1_1 * sc1);
        sumf_m += d8_1 * (dot2_1 * mn1);
        acc[c] += dmf.x * sumf_d - dmf.y * sumf_m;
    }
}

template <bool FUSED_GLU, int ROWS_PER_WARP, int COLS>
static __device__ __forceinline__ void vgemv_q4k_warp_rows(
        const char * __restrict__ w_up_exp,
        const char * __restrict__ w_gate_exp,
        const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst,
        const int (&y_off)[COLS],
        const int (&dst_off)[COLS],
        int row0,
        int nrows_x,
        int nsb,
        size_t stride_row_bytes,
        ggml_glu_op glu_op,
        float glu_limit,
        int lane) {
    static_assert((ROWS_PER_WARP & 1) == 0, "ROWS_PER_WARP must be even");

    const int kbx0    = lane >> 4; // 0 or 1
    const int l16     = lane & 15; // 0..15
    const int j       = l16 >> 2;  // 0..3
    const int sub     = l16 & 3;   // 0..3
    const int jm      = j & 1;
    const uint32_t hi_mask = (uint32_t) -(int32_t) (j >= 2);

    if constexpr (!FUSED_GLU) {
        GGML_UNUSED_VARS(w_gate_exp, glu_op, glu_limit);
        if (nsb == 2) {
            // Fast path for K = 512 (Qwen4 down projection): 1 super-block per half-warp,
            // hoist d8 and weight-independent dot2 (plus quants for COLS <= 2) across all rows,
            // and preload 2 rows simultaneously (576 B/warp in flight).
            const int yb_off = kbx0 * 8 + 2 * j;
            float d8_0[COLS], d8_1[COLS];
            int   dot2_0[COLS], dot2_1[COLS];
            int   u0_c[COLS <= 2 ? COLS : 1];
            int   u1_c[COLS <= 2 ? COLS : 1];
            int   u2_c[COLS <= 2 ? COLS : 1];
            int   u3_c[COLS <= 2 ? COLS : 1];

#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                const block_q8_1 * bq8_0 = vy + y_off[c] + yb_off;
                const block_q8_1 * bq8_1 = bq8_0 + 1;
                d8_0[c] = __low2float(bq8_0->ds);
                d8_1[c] = __low2float(bq8_1->ds);
                const int * q8_0 = (const int *) bq8_0->qs + sub;
                const int * q8_1 = (const int *) bq8_1->qs + sub;
                const int a0 = __ldg(q8_0 + 0);
                const int a1 = __ldg(q8_0 + 4);
                const int a2 = __ldg(q8_1 + 0);
                const int a3 = __ldg(q8_1 + 4);
                dot2_0[c] = ggml_cuda_dp4a(0x01010101, a1, ggml_cuda_dp4a(0x01010101, a0, 0));
                dot2_1[c] = ggml_cuda_dp4a(0x01010101, a3, ggml_cuda_dp4a(0x01010101, a2, 0));
                if constexpr (COLS <= 2) {
                    u0_c[c] = a0;
                    u1_c[c] = a1;
                    u2_c[c] = a2;
                    u3_c[c] = a3;
                }
            }
            if constexpr (COLS > 2) {
                u0_c[0] = 0; u1_c[0] = 0; u2_c[0] = 0; u3_c[0] = 0;
            }

#pragma unroll 1
            for (int p = 0; p < ROWS_PER_WARP; p += 2) {
                const int r_a = row0 + p;
                const int r_b = row0 + p + 1;
                if (r_a >= nrows_x) {
                    break;
                }
                const bool vb = (r_b < nrows_x);

                const char * ba = w_up_exp + (size_t) r_a * stride_row_bytes + (size_t) kbx0 * 144u;
                const char * bb = w_up_exp + (size_t) r_b * stride_row_bytes + (size_t) kbx0 * 144u;

                const uint4 ha  = __ldg((const uint4 *) ba);
                const int * qa  = (const int *)(ba + 16 + 32 * j + 4 * sub);
                const int   v0a = __ldg(qa + 0);
                const int   v1a = __ldg(qa + 4);

                const uint4 hb  = vb ? __ldg((const uint4 *) bb) : make_uint4(0u, 0u, 0u, 0u);
                const int * qb  = (const int *)(bb + 16 + 32 * j + 4 * sub);
                const int   v0b = vb ? __ldg(qb + 0) : 0;
                const int   v1b = vb ? __ldg(qb + 4) : 0;

                vgemv_q4k_finish_row_nsb2<COLS>(
                        ha, v0a, v1a, jm, hi_mask, vy, y_off, yb_off, sub,
                        d8_0, d8_1, dot2_0, dot2_1, u0_c, u1_c, u2_c, u3_c,
                        dst, dst_off, r_a, lane);
                if (vb) {
                    vgemv_q4k_finish_row_nsb2<COLS>(
                            hb, v0b, v1b, jm, hi_mask, vy, y_off, yb_off, sub,
                            d8_0, d8_1, dot2_0, dot2_1, u0_c, u1_c, u2_c, u3_c,
                            dst, dst_off, r_b, lane);
                }
            }
            return;
        }
    }

    // General path (any K != 512 or FUSED_GLU == true)
#pragma unroll 1
    for (int ri = 0; ri < ROWS_PER_WARP; ++ri) {
        const int row = row0 + ri;
        if (row >= nrows_x) {
            break;
        }
        const char * row_u = w_up_exp + (size_t) row * stride_row_bytes;
        [[maybe_unused]] const char * row_g = FUSED_GLU ? (w_gate_exp + (size_t) row * stride_row_bytes) : nullptr;

        float acc_u[COLS];
        [[maybe_unused]] float acc_g[COLS];
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            acc_u[c] = 0.0f;
            if constexpr (FUSED_GLU) {
                acc_g[c] = 0.0f;
            }
        }

        for (int kbx = kbx0; kbx < nsb; kbx += 2) {
            const int yb_off = kbx * 8 + 2 * j;
            vgemv_q4k_sb_step_one<COLS>(row_u + (size_t) kbx * 144u, vy, y_off, yb_off, j, sub, jm, hi_mask, acc_u);
            if constexpr (FUSED_GLU) {
                vgemv_q4k_sb_step_one<COLS>(row_g + (size_t) kbx * 144u, vy, y_off, yb_off, j, sub, jm, hi_mask, acc_g);
            }
        }

#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const float ru = warp_reduce_sum<32>(acc_u[c]);
            [[maybe_unused]] const float rg = FUSED_GLU ? warp_reduce_sum<32>(acc_g[c]) : 0.0f;
            if (lane == 0) {
                dst[dst_off[c] + row] = FUSED_GLU ? ggml_cuda_op_glu_single(glu_op, rg, ru, glu_limit) : ru;
            }
        }
    }
}

template <bool FUSED_GLU, int NWARPS, int ROWS_PER_WARP, int MAX_GROUP>
__launch_bounds__(NWARPS * 32, (NWARPS == 2) ? 12 : 6)
static __global__ void vgemv_exp_q4k_kernel(
        const char * __restrict__ vx_up,
        const char * __restrict__ vx_gate,
        const block_q8_1 * __restrict__ vy,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const int nsb,
        const int nrows_x,
        const int n_ids,
        const int n_tokens,
        const uint3 n_ids_fd,
        const uint3 nchannels_y_fd,
        const int ids_stride,
        const size_t stride_row_bytes,
        const size_t stride_exp_bytes,
        const int stride_channel_y,
        const int stride_col_y,
        const int stride_channel_dst,
        const int stride_col_dst,
        const ggml_glu_op glu_op,
        const float glu_limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const int lane   = (int) threadIdx.x;
    const int warp   = (int) threadIdx.y;
    const int row0   = ((int) blockIdx.x * NWARPS + warp) * ROWS_PER_WARP;
    const int q      = (int) blockIdx.y;
    const int routes = n_ids * n_tokens;

    int me;
    uint64_t mask;
    if (!vgemv_ballot_dedup<MAX_GROUP == 1>(ids, q, routes, n_ids_fd, ids_stride, lane, me, mask)) {
        return;
    }
    if (row0 >= nrows_x) {
        return;
    }
    if (me < 0) {
        vgemv_zero_warp_rows<ROWS_PER_WARP, MAX_GROUP == 1>(
                mask, dst, row0, nrows_x, n_ids_fd, stride_channel_dst, stride_col_dst, lane);
        return;
    }

    const char * w_up_exp   = vx_up + (size_t) me * stride_exp_bytes;
    const char * w_gate_exp = FUSED_GLU ? (vx_gate + (size_t) me * stride_exp_bytes) : nullptr;

    uint64_t left = mask;
    while (left != 0ULL) {
        int y_off[MAX_GROUP];
        int dst_off[MAX_GROUP];
        int m = 0;
#pragma unroll
        for (int c = 0; c < MAX_GROUP; ++c) {
            if (left != 0ULL) {
                const int rt = __ffsll((long long) left) - 1;
                left &= left - 1ULL;
                int tok, rk;
                if constexpr (MAX_GROUP == 1) {
                    tok = 0;
                    rk  = rt;
                } else {
                    const uint2 tr = fast_div_modulo((uint32_t) rt, n_ids_fd);
                    tok = (int) tr.x;
                    rk  = (int) tr.y;
                }
                const int ch = (int) fastmodulo((uint32_t) rk, nchannels_y_fd);
                y_off[c]   = tok * stride_col_y + ch * stride_channel_y;
                dst_off[c] = tok * stride_col_dst + rk * stride_channel_dst;
                ++m;
            } else {
                y_off[c]   = 0;
                dst_off[c] = 0;
            }
        }

        if constexpr (MAX_GROUP == 1) {
            GGML_UNUSED(m);
            const int y1[1] = { y_off[0] };
            const int d1[1] = { dst_off[0] };
            vgemv_q4k_warp_rows<FUSED_GLU, ROWS_PER_WARP, 1>(
                    w_up_exp, w_gate_exp, vy, dst, y1, d1,
                    row0, nrows_x, nsb, stride_row_bytes, glu_op, glu_limit, lane);
        } else {
            if (m == 1) {
                const int y1[1] = { y_off[0] };
                const int d1[1] = { dst_off[0] };
                vgemv_q4k_warp_rows<FUSED_GLU, ROWS_PER_WARP, 1>(
                        w_up_exp, w_gate_exp, vy, dst, y1, d1,
                        row0, nrows_x, nsb, stride_row_bytes, glu_op, glu_limit, lane);
            } else if (m == 2) {
                const int y2[2] = { y_off[0], y_off[1] };
                const int d2[2] = { dst_off[0], dst_off[1] };
                vgemv_q4k_warp_rows<FUSED_GLU, ROWS_PER_WARP, 2>(
                        w_up_exp, w_gate_exp, vy, dst, y2, d2,
                        row0, nrows_x, nsb, stride_row_bytes, glu_op, glu_limit, lane);
            } else if (m == 3) {
                const int y3[3] = { y_off[0], y_off[1], y_off[2] };
                const int d3[3] = { dst_off[0], dst_off[1], dst_off[2] };
                vgemv_q4k_warp_rows<FUSED_GLU, ROWS_PER_WARP, 3>(
                        w_up_exp, w_gate_exp, vy, dst, y3, d3,
                        row0, nrows_x, nsb, stride_row_bytes, glu_op, glu_limit, lane);
            } else {
                vgemv_q4k_warp_rows<FUSED_GLU, ROWS_PER_WARP, MAX_GROUP>(
                        w_up_exp, w_gate_exp, vy, dst, y_off, dst_off,
                        row0, nrows_x, nsb, stride_row_bytes, glu_op, glu_limit, lane);
            }
        }
    }
#else
    GGML_UNUSED_VARS(vx_up, vx_gate, vy, ids, dst, nsb, nrows_x, n_ids, n_tokens,
                     n_ids_fd, nchannels_y_fd, ids_stride, stride_row_bytes, stride_exp_bytes,
                     stride_channel_y, stride_col_y, stride_channel_dst, stride_col_dst, glu_op, glu_limit);
    NO_DEVICE_CODE;
#endif
}

template <bool FUSED_GLU>
static void vgemv_launch_iq4xs(
        const char * vx_up, const char * vx_gate, const block_q8_1 * vy, const int32_t * ids, float * dst,
        int nsb, int nrows_x, int n_ids, int n_tokens, uint3 n_ids_fd, uint3 nchannels_y_fd, int ids_stride,
        size_t stride_row_bytes, size_t stride_exp_bytes,
        int stride_channel_y, int stride_col_y, int stride_channel_dst, int stride_col_dst,
        ggml_glu_op glu_op, float glu_limit, cudaStream_t stream) {
    if (n_tokens == 1) {
        // T = 1: 2 warps x 1 row/warp = 2 rows/CTA (2,048 CTAs on N=512 U=8 -> 24.4 CTAs/SM, 32 warps/SM)
        const dim3 grid((uint32_t)((nrows_x + 1) / 2), (uint32_t)(n_ids * n_tokens), 1);
        const dim3 block(32, 2, 1);
        vgemv_exp_iq4xs_kernel<FUSED_GLU, 2, 1, 1><<<grid, block, 0, stream>>>(
                vx_up, vx_gate, vy, ids, dst, nsb, nrows_x, n_ids, n_tokens,
                n_ids_fd, nchannels_y_fd, ids_stride, stride_row_bytes, stride_exp_bytes,
                stride_channel_y, stride_col_y, stride_channel_dst, stride_col_dst, glu_op, glu_limit);
    } else {
        // T = 2..8: 2 warps x 2 rows/warp = 4 rows/CTA (128 row-CTAs/expert on N=512, 32 warps/SM, 1 pass for m <= 4)
        const dim3 grid((uint32_t)((nrows_x + 3) / 4), (uint32_t)(n_ids * n_tokens), 1);
        const dim3 block(32, 2, 1);
        vgemv_exp_iq4xs_kernel<FUSED_GLU, 2, 2, 4><<<grid, block, 0, stream>>>(
                vx_up, vx_gate, vy, ids, dst, nsb, nrows_x, n_ids, n_tokens,
                n_ids_fd, nchannels_y_fd, ids_stride, stride_row_bytes, stride_exp_bytes,
                stride_channel_y, stride_col_y, stride_channel_dst, stride_col_dst, glu_op, glu_limit);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <bool FUSED_GLU>
static void vgemv_launch_q4k(
        const char * vx_up, const char * vx_gate, const block_q8_1 * vy, const int32_t * ids, float * dst,
        int nsb, int nrows_x, int n_ids, int n_tokens, uint3 n_ids_fd, uint3 nchannels_y_fd, int ids_stride,
        size_t stride_row_bytes, size_t stride_exp_bytes,
        int stride_channel_y, int stride_col_y, int stride_channel_dst, int stride_col_dst,
        ggml_glu_op glu_op, float glu_limit, cudaStream_t stream) {
    if (n_tokens == 1) {
        // T = 1: 4 warps x 2 rows/warp = 8 rows/CTA (2,048 CTAs on N=2048 U=8 -> 24.4 CTAs/SM, 40 warps/SM)
        const dim3 grid((uint32_t)((nrows_x + 7) / 8), (uint32_t)(n_ids * n_tokens), 1);
        const dim3 block(32, 4, 1);
        vgemv_exp_q4k_kernel<FUSED_GLU, 4, 2, 1><<<grid, block, 0, stream>>>(
                vx_up, vx_gate, vy, ids, dst, nsb, nrows_x, n_ids, n_tokens,
                n_ids_fd, nchannels_y_fd, ids_stride, stride_row_bytes, stride_exp_bytes,
                stride_channel_y, stride_col_y, stride_channel_dst, stride_col_dst, glu_op, glu_limit);
    } else {
        // T = 2..8: 2 warps x 8 rows/warp = 16 rows/CTA (128 row-CTAs/expert on N=2048, 8x act/dot2 reuse, 32 warps/SM)
        const dim3 grid((uint32_t)((nrows_x + 15) / 16), (uint32_t)(n_ids * n_tokens), 1);
        const dim3 block(32, 2, 1);
        vgemv_exp_q4k_kernel<FUSED_GLU, 2, 8, 4><<<grid, block, 0, stream>>>(
                vx_up, vx_gate, vy, ids, dst, nsb, nrows_x, n_ids, n_tokens,
                n_ids_fd, nchannels_y_fd, ids_stride, stride_row_bytes, stride_exp_bytes,
                stride_channel_y, stride_col_y, stride_channel_dst, stride_col_dst, glu_op, glu_limit);
    }
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// Wide multi-user kernels (T = 9..32, routes <= 256):
//   - Parallel chunk-leader deduplication (up to 4 routes per CTA, zero while-loop)
//   - MAX_WORDS = 4 (routes <= 128) or 8 (routes <= 256)
//   - Hot experts with > 4 hits split across multiple parallel CTAs (one per 4-hit group)
// ============================================================================
template <int MAX_WORDS>
static __device__ __forceinline__ bool vgemv_ballot_dedup_wide(
        const int32_t * __restrict__ ids,
        int q,
        int routes,
        uint3 n_ids_fd,
        int ids_stride,
        int lane,
        int & me_out,
        int (&rts_out)[4],
        int & m_out) {
    int e[MAX_WORDS];
#pragma unroll
    for (int w = 0; w < MAX_WORDS; ++w) {
        const int r = w * 32 + lane;
        if (r < routes) {
            const uint2 tr = fast_div_modulo((uint32_t) r, n_ids_fd);
            e[w] = ids[(int) tr.x * ids_stride + (int) tr.y];
        } else {
            e[w] = 0;
        }
    }

    const int qw = q >> 5;
    const int ql = q & 31;
    int my_q = 0;
#pragma unroll
    for (int w = 0; w < MAX_WORDS; ++w) {
        if (w == qw) {
            my_q = e[w];
        }
    }
    const int me = __shfl_sync(0xFFFFFFFFu, my_q, ql);

    uint32_t mask[MAX_WORDS];
    int before = 0;
#pragma unroll
    for (int w = 0; w < MAX_WORDS; ++w) {
        const int r = w * 32 + lane;
        mask[w] = __ballot_sync(0xFFFFFFFFu, r < routes && e[w] == me);
        if (w < qw) {
            before += __popc(mask[w]);
        } else if (w == qw) {
            before += __popc(mask[w] & ((1u << ql) - 1u));
        }
    }

    if ((before & 3) != 0) {
        return false;
    }

    int m = 0;
    rts_out[0] = 0;
    rts_out[1] = 0;
    rts_out[2] = 0;
    rts_out[3] = 0;
#pragma unroll
    for (int w = 0; w < MAX_WORDS; ++w) {
        if (w < qw) {
            continue;
        }
        uint32_t bits = mask[w];
        if (w == qw) {
            bits &= (~0u << ql);
        }
        while (bits != 0u && m < 4) {
            const int b = __ffs((int) bits) - 1;
            bits &= bits - 1u;
            rts_out[m++] = w * 32 + b;
        }
    }

    me_out = me;
    m_out  = m;
    return m > 0;
}

template <int ROWS_PER_WARP>
static __device__ __forceinline__ void vgemv_zero_warp_rows_list(
        const int (&rts)[4],
        int m,
        float * __restrict__ dst,
        int row0,
        int nrows_x,
        uint3 n_ids_fd,
        int stride_channel_dst,
        int stride_col_dst,
        int lane) {
    if (lane < ROWS_PER_WARP && row0 + lane < nrows_x) {
        for (int c = 0; c < m; ++c) {
            const uint2 tr = fast_div_modulo((uint32_t) rts[c], n_ids_fd);
            const int tok  = (int) tr.x;
            const int rk   = (int) tr.y;
            dst[rk * stride_channel_dst + tok * stride_col_dst + row0 + lane] = 0.0f;
        }
    }
}

template <bool FUSED_GLU, int NWARPS, int ROWS_PER_WARP, int MAX_WORDS>
__launch_bounds__(NWARPS * 32, (NWARPS == 2) ? 12 : 6)
static __global__ void vgemv_exp_iq4xs_wide_kernel(
        const char * __restrict__ vx_up,
        const char * __restrict__ vx_gate,
        const block_q8_1 * __restrict__ vy,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const int nsb,
        const int nrows_x,
        const int n_ids,
        const int n_tokens,
        const uint3 n_ids_fd,
        const uint3 nchannels_y_fd,
        const int ids_stride,
        const size_t stride_row_bytes,
        const size_t stride_exp_bytes,
        const int stride_channel_y,
        const int stride_col_y,
        const int stride_channel_dst,
        const int stride_col_dst,
        const ggml_glu_op glu_op,
        const float glu_limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const int lane   = (int) threadIdx.x;
    const int warp   = (int) threadIdx.y;
    const int row0   = ((int) blockIdx.x * NWARPS + warp) * ROWS_PER_WARP;
    if (row0 >= nrows_x) {
        return;
    }
    const int q      = (int) blockIdx.y;
    const int routes = n_ids * n_tokens;

    int me;
    int rts[4];
    int m;
    if (!vgemv_ballot_dedup_wide<MAX_WORDS>(ids, q, routes, n_ids_fd, ids_stride, lane, me, rts, m)) {
        return;
    }
    if (me < 0) {
        vgemv_zero_warp_rows_list<ROWS_PER_WARP>(
                rts, m, dst, row0, nrows_x, n_ids_fd, stride_channel_dst, stride_col_dst, lane);
        return;
    }

    const char * w_up_exp   = vx_up + (size_t) me * stride_exp_bytes;
    const char * w_gate_exp = FUSED_GLU ? (vx_gate + (size_t) me * stride_exp_bytes) : nullptr;

    int y_off[4]   = { 0, 0, 0, 0 };
    int dst_off[4] = { 0, 0, 0, 0 };
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < m) {
            const uint2 tr = fast_div_modulo((uint32_t) rts[c], n_ids_fd);
            const int tok  = (int) tr.x;
            const int rk   = (int) tr.y;
            const int ch   = (int) fastmodulo((uint32_t) rk, nchannels_y_fd);
            y_off[c]   = tok * stride_col_y + ch * stride_channel_y;
            dst_off[c] = tok * stride_col_dst + rk * stride_channel_dst;
        }
    }

    if (m == 1) {
        const int y1[1] = { y_off[0] };
        const int d1[1] = { dst_off[0] };
        vgemv_iq4xs_warp_rows<FUSED_GLU, ROWS_PER_WARP, 1>(
                w_up_exp, w_gate_exp, vy, dst, y1, d1,
                row0, nrows_x, nsb, stride_row_bytes, glu_op, glu_limit, lane);
    } else if (m == 2) {
        const int y2[2] = { y_off[0], y_off[1] };
        const int d2[2] = { dst_off[0], dst_off[1] };
        vgemv_iq4xs_warp_rows<FUSED_GLU, ROWS_PER_WARP, 2>(
                w_up_exp, w_gate_exp, vy, dst, y2, d2,
                row0, nrows_x, nsb, stride_row_bytes, glu_op, glu_limit, lane);
    } else if (m == 3) {
        const int y3[3] = { y_off[0], y_off[1], y_off[2] };
        const int d3[3] = { dst_off[0], dst_off[1], dst_off[2] };
        vgemv_iq4xs_warp_rows<FUSED_GLU, ROWS_PER_WARP, 3>(
                w_up_exp, w_gate_exp, vy, dst, y3, d3,
                row0, nrows_x, nsb, stride_row_bytes, glu_op, glu_limit, lane);
    } else {
        vgemv_iq4xs_warp_rows<FUSED_GLU, ROWS_PER_WARP, 4>(
                w_up_exp, w_gate_exp, vy, dst, y_off, dst_off,
                row0, nrows_x, nsb, stride_row_bytes, glu_op, glu_limit, lane);
    }
#else
    GGML_UNUSED_VARS(vx_up, vx_gate, vy, ids, dst, nsb, nrows_x, n_ids, n_tokens,
                     n_ids_fd, nchannels_y_fd, ids_stride, stride_row_bytes, stride_exp_bytes,
                     stride_channel_y, stride_col_y, stride_channel_dst, stride_col_dst, glu_op, glu_limit);
    NO_DEVICE_CODE;
#endif
}

template <bool FUSED_GLU, int NWARPS, int ROWS_PER_WARP, int MAX_WORDS>
__launch_bounds__(NWARPS * 32, (NWARPS == 2) ? 12 : 6)
static __global__ void vgemv_exp_q4k_wide_kernel(
        const char * __restrict__ vx_up,
        const char * __restrict__ vx_gate,
        const block_q8_1 * __restrict__ vy,
        const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const int nsb,
        const int nrows_x,
        const int n_ids,
        const int n_tokens,
        const uint3 n_ids_fd,
        const uint3 nchannels_y_fd,
        const int ids_stride,
        const size_t stride_row_bytes,
        const size_t stride_exp_bytes,
        const int stride_channel_y,
        const int stride_col_y,
        const int stride_channel_dst,
        const int stride_col_dst,
        const ggml_glu_op glu_op,
        const float glu_limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    const int lane   = (int) threadIdx.x;
    const int warp   = (int) threadIdx.y;
    const int row0   = ((int) blockIdx.x * NWARPS + warp) * ROWS_PER_WARP;
    if (row0 >= nrows_x) {
        return;
    }
    const int q      = (int) blockIdx.y;
    const int routes = n_ids * n_tokens;

    int me;
    int rts[4];
    int m;
    if (!vgemv_ballot_dedup_wide<MAX_WORDS>(ids, q, routes, n_ids_fd, ids_stride, lane, me, rts, m)) {
        return;
    }
    if (me < 0) {
        vgemv_zero_warp_rows_list<ROWS_PER_WARP>(
                rts, m, dst, row0, nrows_x, n_ids_fd, stride_channel_dst, stride_col_dst, lane);
        return;
    }

    const char * w_up_exp   = vx_up + (size_t) me * stride_exp_bytes;
    const char * w_gate_exp = FUSED_GLU ? (vx_gate + (size_t) me * stride_exp_bytes) : nullptr;

    int y_off[4]   = { 0, 0, 0, 0 };
    int dst_off[4] = { 0, 0, 0, 0 };
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c < m) {
            const uint2 tr = fast_div_modulo((uint32_t) rts[c], n_ids_fd);
            const int tok  = (int) tr.x;
            const int rk   = (int) tr.y;
            const int ch   = (int) fastmodulo((uint32_t) rk, nchannels_y_fd);
            y_off[c]   = tok * stride_col_y + ch * stride_channel_y;
            dst_off[c] = tok * stride_col_dst + rk * stride_channel_dst;
        }
    }

    if (m == 1) {
        const int y1[1] = { y_off[0] };
        const int d1[1] = { dst_off[0] };
        vgemv_q4k_warp_rows<FUSED_GLU, ROWS_PER_WARP, 1>(
                w_up_exp, w_gate_exp, vy, dst, y1, d1,
                row0, nrows_x, nsb, stride_row_bytes, glu_op, glu_limit, lane);
    } else if (m == 2) {
        const int y2[2] = { y_off[0], y_off[1] };
        const int d2[2] = { dst_off[0], dst_off[1] };
        vgemv_q4k_warp_rows<FUSED_GLU, ROWS_PER_WARP, 2>(
                w_up_exp, w_gate_exp, vy, dst, y2, d2,
                row0, nrows_x, nsb, stride_row_bytes, glu_op, glu_limit, lane);
    } else if (m == 3) {
        const int y3[3] = { y_off[0], y_off[1], y_off[2] };
        const int d3[3] = { dst_off[0], dst_off[1], dst_off[2] };
        vgemv_q4k_warp_rows<FUSED_GLU, ROWS_PER_WARP, 3>(
                w_up_exp, w_gate_exp, vy, dst, y3, d3,
                row0, nrows_x, nsb, stride_row_bytes, glu_op, glu_limit, lane);
    } else {
        vgemv_q4k_warp_rows<FUSED_GLU, ROWS_PER_WARP, 4>(
                w_up_exp, w_gate_exp, vy, dst, y_off, dst_off,
                row0, nrows_x, nsb, stride_row_bytes, glu_op, glu_limit, lane);
    }
#else
    GGML_UNUSED_VARS(vx_up, vx_gate, vy, ids, dst, nsb, nrows_x, n_ids, n_tokens,
                     n_ids_fd, nchannels_y_fd, ids_stride, stride_row_bytes, stride_exp_bytes,
                     stride_channel_y, stride_col_y, stride_channel_dst, stride_col_dst, glu_op, glu_limit);
    NO_DEVICE_CODE;
#endif
}

template <bool FUSED_GLU>
static void vgemv_launch_iq4xs_wide(
        const char * vx_up, const char * vx_gate, const block_q8_1 * vy, const int32_t * ids, float * dst,
        int nsb, int nrows_x, int n_ids, int n_tokens, uint3 n_ids_fd, uint3 nchannels_y_fd, int ids_stride,
        size_t stride_row_bytes, size_t stride_exp_bytes,
        int stride_channel_y, int stride_col_y, int stride_channel_dst, int stride_col_dst,
        ggml_glu_op glu_op, float glu_limit, cudaStream_t stream) {
    const int routes = n_ids * n_tokens;
    const dim3 grid((uint32_t)((nrows_x + 3) / 4), (uint32_t) routes, 1);
    const dim3 block(32, 2, 1);
    if (routes <= 128) {
        vgemv_exp_iq4xs_wide_kernel<FUSED_GLU, 2, 2, 4><<<grid, block, 0, stream>>>(
                vx_up, vx_gate, vy, ids, dst, nsb, nrows_x, n_ids, n_tokens,
                n_ids_fd, nchannels_y_fd, ids_stride, stride_row_bytes, stride_exp_bytes,
                stride_channel_y, stride_col_y, stride_channel_dst, stride_col_dst, glu_op, glu_limit);
    } else {
        vgemv_exp_iq4xs_wide_kernel<FUSED_GLU, 2, 2, 8><<<grid, block, 0, stream>>>(
                vx_up, vx_gate, vy, ids, dst, nsb, nrows_x, n_ids, n_tokens,
                n_ids_fd, nchannels_y_fd, ids_stride, stride_row_bytes, stride_exp_bytes,
                stride_channel_y, stride_col_y, stride_channel_dst, stride_col_dst, glu_op, glu_limit);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <bool FUSED_GLU>
static void vgemv_launch_q4k_wide(
        const char * vx_up, const char * vx_gate, const block_q8_1 * vy, const int32_t * ids, float * dst,
        int nsb, int nrows_x, int n_ids, int n_tokens, uint3 n_ids_fd, uint3 nchannels_y_fd, int ids_stride,
        size_t stride_row_bytes, size_t stride_exp_bytes,
        int stride_channel_y, int stride_col_y, int stride_channel_dst, int stride_col_dst,
        ggml_glu_op glu_op, float glu_limit, cudaStream_t stream) {
    const int routes = n_ids * n_tokens;
    const dim3 grid((uint32_t)((nrows_x + 15) / 16), (uint32_t) routes, 1);
    const dim3 block(32, 2, 1);
    if (routes <= 128) {
        vgemv_exp_q4k_wide_kernel<FUSED_GLU, 2, 8, 4><<<grid, block, 0, stream>>>(
                vx_up, vx_gate, vy, ids, dst, nsb, nrows_x, n_ids, n_tokens,
                n_ids_fd, nchannels_y_fd, ids_stride, stride_row_bytes, stride_exp_bytes,
                stride_channel_y, stride_col_y, stride_channel_dst, stride_col_dst, glu_op, glu_limit);
    } else {
        vgemv_exp_q4k_wide_kernel<FUSED_GLU, 2, 8, 8><<<grid, block, 0, stream>>>(
                vx_up, vx_gate, vy, ids, dst, nsb, nrows_x, n_ids, n_tokens,
                n_ids_fd, nchannels_y_fd, ids_stride, stride_row_bytes, stride_exp_bytes,
                stride_channel_y, stride_col_y, stride_channel_dst, stride_col_dst, glu_op, glu_limit);
    }
    CUDA_CHECK(cudaGetLastError());
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

} // namespace

int64_t ggml_cuda_vgemv_exp_count() {
    return g_vgemv_exp_launches.load(std::memory_order_relaxed);
}

bool ggml_cuda_vgemv_exp_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const void * src1_q8_1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion,
        int64_t stride_channel_y,
        int64_t stride_col_y,
        int64_t stride_channel_dst,
        int64_t stride_col_dst,
        int64_t ids_stride) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!vgemv_exp_enabled() || ids == nullptr || src1_q8_1 == nullptr) {
        return false;
    }

    const ggml_type wtype = src0->type;
    if (wtype != GGML_TYPE_IQ4_XS && wtype != GGML_TYPE_Q4_K) {
        return false;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || warp_size != 32) {
        return false;
    }

    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne1  = dst->ne[1]; // n_ids
    const int64_t ne2  = dst->ne[2]; // n_tokens

    if (src0->ne[3] != 1 || src1->ne[3] != 1 || dst->ne[3] != 1 ||
            ne00 <= 0 || (ne00 % QK_K) != 0 || ne00 > INT_MAX || src1->ne[0] != ne00 ||
            ne01 <= 1 || ne01 > INT_MAX || dst->ne[0] != ne01 ||
            ne02 <= 0 || ne02 > INT_MAX ||
            ne2 < 1 || ne2 > 8 || src1->ne[2] != ne2 ||
            ne1 < 1 || ne1 * ne2 > 64 || ids->ne[0] != ne1 || ids->ne[1] != ne2 ||
            ne11 < 1 || ne11 > ne1) {
        return false;
    }

    const int64_t nsb64 = ne00 / QK_K;
    if (stride_channel_y < 0 || stride_col_y < 0 || stride_channel_dst < 0 || stride_col_dst < 0 ||
            ids_stride < 0 || ids_stride > INT_MAX ||
            ne2 * stride_col_y + ne11 * stride_channel_y + nsb64 * 8 > INT_MAX ||
            ne2 * stride_col_dst + ne1 * stride_channel_dst + ne01 > INT_MAX) {
        return false;
    }

    const size_t ts0       = ggml_type_size(wtype);
    const size_t min_align = (wtype == GGML_TYPE_Q4_K) ? 16u : 8u;
    if (src0->nb[0] != ts0 || (src0->nb[1] % min_align) != 0 || (src0->nb[2] % min_align) != 0 ||
            ((uintptr_t) src0->data % min_align) != 0 ||
            ((uintptr_t) src1_q8_1 % alignof(int)) != 0 ||
            dst->nb[0]  != sizeof(float) || (dst->nb[1]  % sizeof(float)) != 0 || (dst->nb[2] % sizeof(float)) != 0 ||
            ((uintptr_t) dst->data % sizeof(float)) != 0 ||
            ids->nb[0]  != sizeof(int32_t) || (ids->nb[1] % sizeof(int32_t)) != 0 ||
            ((uintptr_t) ids->data % sizeof(int32_t)) != 0) {
        return false;
    }

    const char * vx_gate = nullptr;
    ggml_glu_op  glu_op  = GGML_GLU_OP_SWIGLU;
    float        glu_lim = 0.0f;
    bool         fused   = false;
    if (fusion != nullptr) {
        if (fusion->x_bias != nullptr || fusion->gate_bias != nullptr ||
                fusion->x_scale != nullptr || fusion->gate_scale != nullptr ||
                fusion->shared_up != nullptr || fusion->shared_gate != nullptr || fusion->shared_dst != nullptr) {
            return false;
        }
        if (fusion->gate != nullptr) {
            if (fusion->gate->type != wtype || !ggml_are_same_stride(fusion->gate, src0) ||
                    ((uintptr_t) fusion->gate->data % min_align) != 0) {
                return false;
            }
            vx_gate = (const char *) fusion->gate->data;
            glu_op  = fusion->glu_op;
            glu_lim = fusion->glu_limit;
            fused   = true;
        }
    }

    const int    nsb              = (int) nsb64;
    const int    nrows_x          = (int) ne01;
    const int    n_ids            = (int) ne1;
    const int    n_tokens         = (int) ne2;
    const uint3  n_ids_fd         = init_fastdiv_values((uint64_t) ne1);
    const uint3  nchannels_y_fd   = init_fastdiv_values((uint64_t) ne11);
    const size_t stride_row_bytes = src0->nb[1];
    const size_t stride_exp_bytes = src0->nb[2];

    const char *       vx_up  = (const char *)       src0->data;
    const block_q8_1 * vy     = (const block_q8_1 *) src1_q8_1;
    const int32_t *    ids_d  = (const int32_t *)    ids->data;
    float *            dst_d  = (float *)            dst->data;
    cudaStream_t       stream = ctx.stream();

    if (wtype == GGML_TYPE_IQ4_XS) {
        if (fused) {
            vgemv_launch_iq4xs<true>(
                    vx_up, vx_gate, vy, ids_d, dst_d,
                    nsb, nrows_x, n_ids, n_tokens, n_ids_fd, nchannels_y_fd, (int) ids_stride,
                    stride_row_bytes, stride_exp_bytes,
                    (int) stride_channel_y, (int) stride_col_y, (int) stride_channel_dst, (int) stride_col_dst,
                    glu_op, glu_lim, stream);
        } else {
            vgemv_launch_iq4xs<false>(
                    vx_up, nullptr, vy, ids_d, dst_d,
                    nsb, nrows_x, n_ids, n_tokens, n_ids_fd, nchannels_y_fd, (int) ids_stride,
                    stride_row_bytes, stride_exp_bytes,
                    (int) stride_channel_y, (int) stride_col_y, (int) stride_channel_dst, (int) stride_col_dst,
                    glu_op, glu_lim, stream);
        }
        g_vgemv_exp_iq4xs_launches.fetch_add(1, std::memory_order_relaxed);
    } else {
        if (fused) {
            vgemv_launch_q4k<true>(
                    vx_up, vx_gate, vy, ids_d, dst_d,
                    nsb, nrows_x, n_ids, n_tokens, n_ids_fd, nchannels_y_fd, (int) ids_stride,
                    stride_row_bytes, stride_exp_bytes,
                    (int) stride_channel_y, (int) stride_col_y, (int) stride_channel_dst, (int) stride_col_dst,
                    glu_op, glu_lim, stream);
        } else {
            vgemv_launch_q4k<false>(
                    vx_up, nullptr, vy, ids_d, dst_d,
                    nsb, nrows_x, n_ids, n_tokens, n_ids_fd, nchannels_y_fd, (int) ids_stride,
                    stride_row_bytes, stride_exp_bytes,
                    (int) stride_channel_y, (int) stride_col_y, (int) stride_channel_dst, (int) stride_col_dst,
                    glu_op, glu_lim, stream);
        }
        g_vgemv_exp_q4k_launches.fetch_add(1, std::memory_order_relaxed);
    }

    const int64_t total = g_vgemv_exp_launches.fetch_add(1, std::memory_order_relaxed) + 1;
    if (total == 1) {
        GGML_LOG_WARN("[VGEMV] experts: iq4_xs/q4_k grouped dp4a T=1..8\n");
        std::atexit(vgemv_exp_atexit_log);
    } else if ((total % 1000) == 0) {
        GGML_LOG_WARN("[VGEMV] experts: launches=%lld (iq4_xs=%lld, q4_k=%lld)\n",
                (long long) total,
                (long long) g_vgemv_exp_iq4xs_launches.load(std::memory_order_relaxed),
                (long long) g_vgemv_exp_q4k_launches.load(std::memory_order_relaxed));
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, src0, src1, src1_q8_1, ids, dst, fusion,
                     stride_channel_y, stride_col_y, stride_channel_dst, stride_col_dst, ids_stride);
    return false;
#endif
}

bool ggml_cuda_vgemv_exp_wide_supported(
        int cc,
        int warp_size,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        const ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!vgemv_wide_enabled() || src0 == nullptr || src1 == nullptr || ids == nullptr || dst == nullptr) {
        return false;
    }

    const ggml_type wtype = src0->type;
    if (wtype != GGML_TYPE_IQ4_XS && wtype != GGML_TYPE_Q4_K) {
        return false;
    }

    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || warp_size != 32) {
        return false;
    }

    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }

    if (src0->buffer != nullptr &&
            ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
            src0->view_src != nullptr) {
        return false;
    }

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne1  = dst->ne[1]; // n_ids
    const int64_t ne2  = dst->ne[2]; // n_tokens

    if (src0->ne[3] != 1 || src1->ne[3] != 1 || dst->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            ne00 <= 0 || (ne00 % QK_K) != 0 || ne00 > INT_MAX || src1->ne[0] != ne00 ||
            ne01 <= 1 || ne01 > INT_MAX || dst->ne[0] != ne01 ||
            ne02 <= 0 || ne02 > INT_MAX ||
            ne2 <= 8 || ne2 > 32 || ne2 > vgemv_wide_max() || src1->ne[2] != ne2 ||
            ne1 < 1 || ne1 * ne2 > 256 || ids->ne[0] != ne1 || ids->ne[1] != ne2 ||
            ne11 < 1 || ne11 > ne1) {
        return false;
    }

    const size_t ts0       = ggml_type_size(wtype);
    const size_t min_align = (wtype == GGML_TYPE_Q4_K) ? 16u : 8u;
    if (src0->nb[0] != ts0 || (src0->nb[1] % min_align) != 0 || (src0->nb[2] % min_align) != 0 ||
            ((uintptr_t) src0->data % min_align) != 0 ||
            src1->nb[0] != sizeof(float) || (src1->nb[1] % sizeof(float)) != 0 ||
            (src1->nb[2] % sizeof(float)) != 0 || (src1->nb[3] % sizeof(float)) != 0 ||
            dst->nb[0]  != sizeof(float) || (dst->nb[1]  % sizeof(float)) != 0 || (dst->nb[2] % sizeof(float)) != 0 ||
            ((uintptr_t) dst->data % sizeof(float)) != 0 ||
            ids->nb[0]  != sizeof(int32_t) || (ids->nb[1] % sizeof(int32_t)) != 0 ||
            ((uintptr_t) ids->data % sizeof(int32_t)) != 0) {
        return false;
    }

    const int64_t ne10_padded        = GGML_PAD(ne00, MATRIX_ROW_PADDING);
    const int64_t s11                = ne10_padded / QK8_1;
    const int64_t s12                = ne11 * s11;
    const int64_t stride_channel_dst = dst->nb[1] / sizeof(float);
    const int64_t stride_col_dst     = dst->nb[2] / sizeof(float);
    const int64_t ids_stride         = ids->nb[1] / sizeof(int32_t);
    const int64_t nsb64              = ne00 / QK_K;

    if (s11 < 0 || s12 < 0 || stride_channel_dst < 0 || stride_col_dst < 0 ||
            ids_stride < 0 || ids_stride > INT_MAX ||
            (ne2 - 1) * ids_stride + ne1 > INT_MAX ||
            ne2 * s12 + ne11 * s11 + nsb64 * 8 > INT_MAX ||
            ne2 * stride_col_dst + ne1 * stride_channel_dst + ne01 > INT_MAX) {
        return false;
    }

    if (fusion != nullptr) {
        if (fusion->x_bias != nullptr || fusion->gate_bias != nullptr ||
                fusion->x_scale != nullptr || fusion->gate_scale != nullptr ||
                fusion->shared_up != nullptr || fusion->shared_gate != nullptr || fusion->shared_dst != nullptr) {
            return false;
        }
        if (fusion->gate != nullptr) {
            if (fusion->gate->type != wtype || !ggml_are_same_stride(fusion->gate, src0) ||
                    ((uintptr_t) fusion->gate->data % min_align) != 0) {
                return false;
            }
            if (fusion->gate->buffer != nullptr &&
                    ggml_backend_buffer_get_usage(fusion->gate->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                    ggml_nbytes(fusion->gate) != ggml_backend_buffer_get_alloc_size(fusion->gate->buffer, fusion->gate) &&
                    fusion->gate->view_src != nullptr) {
                return false;
            }
        }
    }

    return true;
#else
    GGML_UNUSED_VARS(cc, warp_size, src0, src1, ids, dst, fusion);
    return false;
#endif
}

bool ggml_cuda_vgemv_exp_wide_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    if (!ggml_cuda_vgemv_exp_wide_supported(cc, warp_size, src0, src1, ids, dst, fusion)) {
        return false;
    }

    cudaStream_t stream = ctx.stream();

    // Clear potential padding on compute-buffer weights (matches ggml_cuda_mul_mat_vec_q).
    auto clear_compute_pad = [&](const ggml_tensor * w) {
        if (w != nullptr && w->buffer != nullptr &&
                ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t size_data  = ggml_nbytes(w);
            const size_t size_alloc = ggml_backend_buffer_get_alloc_size(w->buffer, w);
            if (size_alloc > size_data) {
                GGML_ASSERT(ggml_is_contiguously_allocated(w));
                GGML_ASSERT(!w->view_src);
                CUDA_CHECK(cudaMemsetAsync((char *) w->data + size_data, 0, size_alloc - size_data, stream));
            }
        }
    };
    clear_compute_pad(src0);
    if (fusion != nullptr && fusion->gate != nullptr) {
        clear_compute_pad(fusion->gate);
    }

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    const int64_t ne1  = dst->ne[1];
    const int64_t ne2  = dst->ne[2];

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  q8_bytes    = (size_t) ne13 * ne12 * ne11 * ne10_padded * sizeof(block_q8_1) / QK8_1;
    ggml_cuda_pool_alloc<char> src1_q8_1_local(ctx.pool(), q8_bytes);

    const int64_t s11_in = src1->nb[1] / sizeof(float);
    const int64_t s12_in = src1->nb[2] / sizeof(float);
    const int64_t s13_in = src1->nb[3] / sizeof(float);
    quantize_row_q8_1_cuda(
            (const float *) src1->data, nullptr, src1_q8_1_local.ptr, src0->type,
            ne10, s11_in, s12_in, s13_in, ne10_padded, ne11, ne12, ne13, stream);

    const int64_t stride_channel_y   = ne10_padded / QK8_1;
    const int64_t stride_col_y       = ne11 * stride_channel_y;
    const int64_t stride_channel_dst = dst->nb[1] / sizeof(float);
    const int64_t stride_col_dst     = dst->nb[2] / sizeof(float);
    const int64_t ids_stride         = ids->nb[1] / sizeof(int32_t);

    const char * vx_gate = (fusion != nullptr && fusion->gate != nullptr) ? (const char *) fusion->gate->data : nullptr;
    const bool   fused   = vx_gate != nullptr;
    const ggml_glu_op glu_op  = fused ? fusion->glu_op    : GGML_GLU_OP_SWIGLU;
    const float       glu_lim = fused ? fusion->glu_limit : 0.0f;

    const int    nsb              = (int)(ne00 / QK_K);
    const int    nrows_x          = (int) ne01;
    const int    n_ids            = (int) ne1;
    const int    n_tokens         = (int) ne2;
    const uint3  n_ids_fd         = init_fastdiv_values((uint64_t) ne1);
    const uint3  nchannels_y_fd   = init_fastdiv_values((uint64_t) ne11);
    const size_t stride_row_bytes = src0->nb[1];
    const size_t stride_exp_bytes = src0->nb[2];

    const char *       vx_up = (const char *)       src0->data;
    const block_q8_1 * vy    = (const block_q8_1 *) src1_q8_1_local.ptr;
    const int32_t *    ids_d = (const int32_t *)    ids->data;
    float *            dst_d = (float *)            dst->data;

    if (src0->type == GGML_TYPE_IQ4_XS) {
        if (fused) {
            vgemv_launch_iq4xs_wide<true>(
                    vx_up, vx_gate, vy, ids_d, dst_d,
                    nsb, nrows_x, n_ids, n_tokens, n_ids_fd, nchannels_y_fd, (int) ids_stride,
                    stride_row_bytes, stride_exp_bytes,
                    (int) stride_channel_y, (int) stride_col_y, (int) stride_channel_dst, (int) stride_col_dst,
                    glu_op, glu_lim, stream);
        } else {
            vgemv_launch_iq4xs_wide<false>(
                    vx_up, nullptr, vy, ids_d, dst_d,
                    nsb, nrows_x, n_ids, n_tokens, n_ids_fd, nchannels_y_fd, (int) ids_stride,
                    stride_row_bytes, stride_exp_bytes,
                    (int) stride_channel_y, (int) stride_col_y, (int) stride_channel_dst, (int) stride_col_dst,
                    glu_op, glu_lim, stream);
        }
    } else {
        if (fused) {
            vgemv_launch_q4k_wide<true>(
                    vx_up, vx_gate, vy, ids_d, dst_d,
                    nsb, nrows_x, n_ids, n_tokens, n_ids_fd, nchannels_y_fd, (int) ids_stride,
                    stride_row_bytes, stride_exp_bytes,
                    (int) stride_channel_y, (int) stride_col_y, (int) stride_channel_dst, (int) stride_col_dst,
                    glu_op, glu_lim, stream);
        } else {
            vgemv_launch_q4k_wide<false>(
                    vx_up, nullptr, vy, ids_d, dst_d,
                    nsb, nrows_x, n_ids, n_tokens, n_ids_fd, nchannels_y_fd, (int) ids_stride,
                    stride_row_bytes, stride_exp_bytes,
                    (int) stride_channel_y, (int) stride_col_y, (int) stride_channel_dst, (int) stride_col_dst,
                    glu_op, glu_lim, stream);
        }
    }

    const int64_t total = g_vgemv_wide_launches.fetch_add(1, std::memory_order_relaxed) + 1;
    if (total == 1) {
        GGML_LOG_WARN("[Q4_MU_WIDE] vgemv-exp engaged (T=9..32, routes<=256, type=%s, fused=%d)\n",
                ggml_type_name(src0->type), fused ? 1 : 0);
    }
    return true;
#else
    GGML_UNUSED_VARS(ctx, src0, src1, ids, dst, fusion);
    return false;
#endif
}
