#pragma once

// Bench-only copy of the mmid-mxfp4-down GEMV kernels as of de00bc7d9 (6-PRMT decode, dp4a from 0 + I2F), so
// test-nano-fused-relu2-mxfp4-cuda can time them against the current 4-PRMT + zero-I2F kernels. Not built into ggml.

#include "mmid-mxfp4-down-kernels.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace mmid_legacy {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

using mmid_mxfp4_down::read_exp;
using mmid_mxfp4_down::pop_next_route;

static __device__ __forceinline__ int2 decode_interleaved(uint32_t q4) {
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t l0  = __byte_perm(MMID_MXFP4_DOWN_LUT_W0, MMID_MXFP4_DOWN_LUT_W1, q4);
    const uint32_t h0  = __byte_perm(MMID_MXFP4_DOWN_LUT_W2, MMID_MXFP4_DOWN_LUT_W3, q4);
    const uint32_t l1  = __byte_perm(MMID_MXFP4_DOWN_LUT_W0, MMID_MXFP4_DOWN_LUT_W1, q4 >> 16);
    const uint32_t h1  = __byte_perm(MMID_MXFP4_DOWN_LUT_W2, MMID_MXFP4_DOWN_LUT_W3, q4 >> 16);
    return make_int2((int) __byte_perm(l0, h0, sel), (int) __byte_perm(l1, h1, sel >> 16));
}

template <int NC>
static __device__ __forceinline__ void eval_row_group(
        const uint8_t * __restrict__ row_u8,
        const int8_t  * __restrict__ q8_qs,
        const half    * __restrict__ q8_d,
        float         * __restrict__ Y,
        const int (&rts)[NC],
        int nb, int g_row, int n_ids, int ne11, int64_t y_s1, int64_t y_s2, int lane) {
    const uint32_t * row_u32 = reinterpret_cast<const uint32_t *>(row_u8);
    const int half_idx = lane & 1;
    const int k_start  = lane >> 1;

    int x_off[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        const int xvec = (ne11 == 1) ? (rts[j] / n_ids) : rts[j];
        x_off[j] = xvec * nb;
    }

    float acc[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        acc[j] = 0.0f;
    }

    for (int kbx = k_start; kbx < nb; kbx += 16) {
        const int off_b = kbx * MMID_MXFP4_DOWN_BLK_BYTES;
        const int off_q = off_b + 1 + 8 * half_idx;
        const int w_q   = off_q >> 2;
        const uint32_t sh_q = (uint32_t) ((off_q & 3) * 8);
        const uint8_t  e  = __ldg(row_u8 + off_b);
        const uint32_t u0 = __ldg(row_u32 + w_q + 0);
        const uint32_t u1 = __ldg(row_u32 + w_q + 1);
        const uint32_t u2 = __ldg(row_u32 + ((off_q + 7) >> 2));
        const int2 v0 = decode_interleaved(__funnelshift_r(u0, u1, sh_q));
        const int2 v1 = decode_interleaved(__funnelshift_r(u1, u2, sh_q));
        const float de = ggml_cuda_e8m0_to_fp32(e) * 0.5f;

#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const int   bidx = x_off[j] + kbx;
            const int4  x4   = __ldg(reinterpret_cast<const int4 *>(q8_qs + (int64_t) bidx * 32 + half_idx * 16));
            const float xd   = __half2float(__ldg(q8_d + bidx));
            int sumi = ggml_cuda_dp4a(v0.x, x4.x, 0);
            sumi     = ggml_cuda_dp4a(v0.y, x4.y, sumi);
            sumi     = ggml_cuda_dp4a(v1.x, x4.z, sumi);
            sumi     = ggml_cuda_dp4a(v1.y, x4.w, sumi);
            acc[j] = __fmaf_rn(de * xd, (float) sumi, acc[j]);
        }
    }

#pragma unroll
    for (int j = 0; j < NC; ++j) {
        const float s = warp_reduce_sum<32>(acc[j]);
        if (lane == 0) {
            const int rt = rts[j];
            const int rs = rt % n_ids;
            const int rt_tok = rt / n_ids;
            Y[(int64_t) rt_tok * y_s2 + (int64_t) rs * y_s1 + g_row] = s;
        }
    }
}


#endif // __CUDA_ARCH__ >= 800

// =================================================================================================
// Launch 2a (n_tok == 1): 4-warp cooperative-K with streaming __ldcs (37 regs, 384 B smem, 12 CTAs/SM).
//   0-ULP bit-identical to stock mul_mat_vec_q<GGML_TYPE_MXFP4, 1>.
//   Grid: (M, n_ids), Block: 128 (4 warps).
// =================================================================================================
static __global__ void __launch_bounds__(128, 12)
k_gemv_t1(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ q8_qs,
        const half    * __restrict__ q8_d,
        const int32_t * __restrict__ ids,
        float         * __restrict__ Y,
        int M, int nb, int n_exp, int n_ids, int ne11,
        int64_t w_nb2, int64_t y_s1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int row = (int) blockIdx.x;
    const int r0  = (int) blockIdx.y;
    if (row >= M || r0 >= n_ids) {
        return;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t eid = __ldg(ids + r0);
    if (eid < 0 || eid >= n_exp) {
        if (tid == 0) {
            Y[(int64_t) r0 * y_s1 + row] = 0.0f;
        }
        return;
    }

    const uint8_t  * row_u8  = W + (int64_t) eid * w_nb2 + (int64_t) row * nb * MMID_MXFP4_DOWN_BLK_BYTES;
    const uint32_t * row_u32 = reinterpret_cast<const uint32_t *>(row_u8);
    const int half_idx = lane & 1;
    const int x_off    = (ne11 == 1) ? 0 : (r0 * nb);

    float acc = 0.0f;
    for (int kbx = tid >> 1; kbx < nb; kbx += 64) {
        const int off_b = kbx * MMID_MXFP4_DOWN_BLK_BYTES;
        const int off_q = off_b + 1 + 8 * half_idx;
        const int w_q   = off_q >> 2;
        const uint32_t sh_q = (uint32_t) ((off_q & 3) * 8);
        const uint8_t  e  = __ldcs(row_u8 + off_b);
        const uint32_t u0 = __ldcs(row_u32 + w_q + 0);
        const uint32_t u1 = __ldcs(row_u32 + w_q + 1);
        const uint32_t u2 = __ldcs(row_u32 + ((off_q + 7) >> 2));
        const int2 v0 = decode_interleaved(__funnelshift_r(u0, u1, sh_q));
        const int2 v1 = decode_interleaved(__funnelshift_r(u1, u2, sh_q));
        const float de = ggml_cuda_e8m0_to_fp32(e) * 0.5f;

        const int   bidx = x_off + kbx;
        const int4  x4   = __ldg(reinterpret_cast<const int4 *>(q8_qs + (int64_t) bidx * 32 + half_idx * 16));
        const float xd   = __half2float(__ldg(q8_d + bidx));
        int sumi = ggml_cuda_dp4a(v0.x, x4.x, 0);
        sumi     = ggml_cuda_dp4a(v0.y, x4.y, sumi);
        sumi     = ggml_cuda_dp4a(v1.x, x4.z, sumi);
        sumi     = ggml_cuda_dp4a(v1.y, x4.w, sumi);
        acc = __fmaf_rn(de * xd, (float) sumi, acc);
    }

    __shared__ float s_red[3][32];
    if (warp > 0) {
        s_red[warp - 1][lane] = acc;
    }
    __syncthreads();
    if (warp == 0) {
        acc += s_red[0][lane];
        acc += s_red[1][lane];
        acc += s_red[2][lane];
        acc = warp_reduce_sum<32>(acc);
        if (lane == 0) {
            Y[(int64_t) r0 * y_s1 + row] = acc;
        }
    }
#else
    (void) W; (void) q8_qs; (void) q8_d; (void) ids; (void) Y;
    (void) M; (void) nb; (void) n_exp; (void) n_ids; (void) ne11;
    (void) w_nb2; (void) y_s1;
#endif
}

// =================================================================================================
// Launch 2b (n_tok = 2..8): 0-SMEM, 0-__syncthreads, 1-row/warp deduplicated branchless GEMV.
//   0-ULP bit-identical to stock mul_mat_vec_q_moe<GGML_TYPE_MXFP4> for n_tok = 2..7.
//   Grid: (ceil(M / 4), n_routes), Block: 128 (4 warps x 1 row/warp).
//   <= 64 regs, 0 spills, 8 CTAs/SM (32 warps/SM) across MAX_FC in {2, 3, 4, 6}.
// =================================================================================================
template <int MAX_FC>
static __global__ void __launch_bounds__(128, 8)
k_gemv(
        const uint8_t * __restrict__ W,
        const int8_t  * __restrict__ q8_qs,
        const half    * __restrict__ q8_d,
        const int32_t * __restrict__ ids,
        float         * __restrict__ Y,
        int M, int nb, int n_exp, int n_ids, int n_tok, int ne11,
        int64_t w_nb2, int64_t y_s1, int64_t y_s2, int ids_stride) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NWARPS = 4;
    const int row0     = (int) blockIdx.x * NWARPS;
    const int r0       = (int) blockIdx.y;
    const int n_routes = n_ids * n_tok;
    if (row0 >= M || r0 >= n_routes) {
        return;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool ids_contig = (ids_stride == n_ids);
    const int32_t eid = read_exp(ids, r0, n_ids, ids_stride, ids_contig);

    // Invalid/skipped route check BEFORE deduplication so every skipped slot zeroes its own dst rows.
    if (eid < 0 || eid >= n_exp) {
        if (tid < NWARPS && (row0 + tid) < M) {
            const int s0 = r0 % n_ids;
            const int t0 = r0 / n_ids;
            Y[(int64_t) t0 * y_s2 + (int64_t) s0 * y_s1 + row0 + tid] = 0.0f;
        }
        return;
    }

    const int g_row = row0 + warp;
    if (g_row >= M) {
        return;
    }

    // Single-pass 4-word warp-ballot leader check + route collection (0 B SMEM, 0 __syncthreads).
    uint32_t mask[4] = {0u, 0u, 0u, 0u};
    int total_m = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const int base = w * 32;
        if (base < n_routes) {
            const int j = base + lane;
            const bool hit = (j < n_routes) && (read_exp(ids, j, n_ids, ids_stride, ids_contig) == eid);
            const uint32_t b = __ballot_sync(0xffffffffu, hit);
            if (base < r0) {
                const uint32_t pre_mask = (r0 - base >= 32) ? 0xffffffffu : ((1u << (r0 - base)) - 1u);
                if (b & pre_mask) {
                    return;
                }
            }
            mask[w] = b;
            total_m += __popc(b);
        }
    }

    const uint8_t * row_u8 = W + (int64_t) eid * w_nb2 + (int64_t) g_row * nb * MMID_MXFP4_DOWN_BLK_BYTES;

    int rem = total_m;
    while (rem > 0) {
        const int nc = min(MAX_FC, rem);
        rem -= nc;

        if (nc == 1) {
            const int rts[1] = { pop_next_route(mask) };
            eval_row_group<1>(row_u8, q8_qs, q8_d, Y, rts, nb, g_row, n_ids, ne11, y_s1, y_s2, lane);
        } else if constexpr (MAX_FC >= 2) {
            if (nc == 2) {
                const int rts[2] = { pop_next_route(mask), pop_next_route(mask) };
                eval_row_group<2>(row_u8, q8_qs, q8_d, Y, rts, nb, g_row, n_ids, ne11, y_s1, y_s2, lane);
            } else if constexpr (MAX_FC >= 3) {
                if (nc == 3) {
                    const int rts[3] = { pop_next_route(mask), pop_next_route(mask), pop_next_route(mask) };
                    eval_row_group<3>(row_u8, q8_qs, q8_d, Y, rts, nb, g_row, n_ids, ne11, y_s1, y_s2, lane);
                } else if constexpr (MAX_FC >= 4) {
                    if (nc == 4) {
                        const int rts[4] = {
                            pop_next_route(mask), pop_next_route(mask),
                            pop_next_route(mask), pop_next_route(mask)
                        };
                        eval_row_group<4>(row_u8, q8_qs, q8_d, Y, rts, nb, g_row, n_ids, ne11, y_s1, y_s2, lane);
                    } else if constexpr (MAX_FC >= 6) {
                        if (nc == 5) {
                            const int rts[5] = {
                                pop_next_route(mask), pop_next_route(mask),
                                pop_next_route(mask), pop_next_route(mask),
                                pop_next_route(mask)
                            };
                            eval_row_group<5>(row_u8, q8_qs, q8_d, Y, rts, nb, g_row, n_ids, ne11, y_s1, y_s2, lane);
                        } else {
                            const int rts[6] = {
                                pop_next_route(mask), pop_next_route(mask),
                                pop_next_route(mask), pop_next_route(mask),
                                pop_next_route(mask), pop_next_route(mask)
                            };
                            eval_row_group<6>(row_u8, q8_qs, q8_d, Y, rts, nb, g_row, n_ids, ne11, y_s1, y_s2, lane);
                        }
                    }
                }
            }
        }
    }
#else
    (void) W; (void) q8_qs; (void) q8_d; (void) ids; (void) Y;
    (void) M; (void) nb; (void) n_exp; (void) n_ids; (void) n_tok; (void) ne11;
    (void) w_nb2; (void) y_s1; (void) y_s2; (void) ids_stride;
#endif
}

} // namespace mmid_legacy

#endif // !GGML_USE_HIP && !GGML_USE_MUSA
