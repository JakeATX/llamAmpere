#pragma once

// K4: High-throughput zero-spill cp.async W4A8 prefill kernel for GGML_TYPE_S4G64.
// Supports:
//   - DEEP=true  (default): single-barrier ring-buffered cp.async pipeline with bank-conflict-free
//     XOR-swizzled X_STRIDE=64 SMEM, async 4 B xs staging, and ldmatrix.x4 double-buffering on BN=64.
//       BN=64  (5-stage, ~43.8 KB static SMEM, 4 units / K=256 in flight, 2 CTAs/SM)
//       BN=128 (3-stage, ~39.7 KB static SMEM, 2 units / K=128 in flight, 2 CTAs/SM)
//   - DEEP=false (kill switch GGML_CUDA_S4G64_PF_DEEP=0): legacy 2-barrier X_STRIDE=80 pipeline
//       BN=64  (3-stage, ~29.4 KB SMEM), BN=128 (2-stage, ~30.5 KB SMEM).
// Once-per-K64 weight unpack reused across all N-tiles, 2D L2-aware CTA swizzle on dense prefill,
// selective L2::evict_first (off on multi-N-tile), arbitrary N tail safety, dense MUL_MAT and
// grouped-MoE MUL_MAT_ID, and zero register spills.

#include "s4g64-decode.cuh"

#include <stddef.h>

template <int BN, bool DEEP>
struct S4g64PfStageSmem;

template <int BN>
struct __align__(16) S4g64PfStageSmem<BN, false> {
    S4g64SmemUnit w[8];
    int8_t        xq[BN][80]; // 80 B/tok -> 20 banks -> 0 bank conflicts on ldmatrix.x4
    float         xs[BN];
};

template <int BN>
struct __align__(128) S4g64PfStageSmem<BN, true> {
    S4g64SmemUnit w[8];
    int8_t        xq[BN][64]; // 64 B/tok + XOR swizzle -> 0 bank conflicts, -16 B/tok/stage
    float         xs[BN];
};

template <int BN, int STAGES, bool USE_ID, bool L2_EF = false, bool DEEP = false>
__global__ void __launch_bounds__(256, 2)
k_s4g64_w4a8_prefill(
        const void *   __restrict__ w_data,
        const int8_t * __restrict__ x_q,
        const float *  __restrict__ xs,
        float *        __restrict__ y_out,
        int            M,
        int            K,
        int            N,
        int            xs_stride,
        int64_t        exp_w_stride_bytes,
        S4g64IdMap     idmap,
        float          tensor_scale,
        int            swizzle_group_m = 0) {
    static_assert(BN == 64 || BN == 128, "BN must be 64 or 128");
    static_assert((!DEEP && (STAGES == 2 || STAGES == 3)) ||
                  (DEEP && (STAGES >= 3 && STAGES <= 6)),
                  "Unsupported STAGES for S4G64 prefill kernel");

    using StageSmem = S4g64PfStageSmem<BN, DEEP>;
    static_assert(sizeof(StageSmem) * STAGES + (USE_ID ? BN : 1) * sizeof(int) + 128 <= 49152,
                  "S4G64 prefill static SMEM exceeds 48 KiB (2 CTAs/SM)");

    constexpr int BM       = 128;
    constexpr int NW_UNITS = BM / 16;          // 8 slabs
    constexpr int WN_TILES = (BN / 2) / 8;     // 4 (BN=64) or 8 (BN=128)
    constexpr int X_STRIDE = DEEP ? 64 : 80;

    int m_tile = blockIdx.x;
    int n_tile = blockIdx.y;
    if constexpr (!USE_ID) {
        s4g64_l2_swizzle_2d(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, swizzle_group_m, m_tile, n_tile);
    }

    const int n_units     = K >> 6;
    const int n_slabs_m   = (M + 15) >> 4;
    const int m_slab_base = m_tile * NW_UNITS;
    if (m_slab_base >= n_slabs_m) return;

    int exp_id = 0, n_start = 0, n_valid = 0;
    if constexpr (USE_ID) {
        const int n_tiles = idmap.hdr[0];
        if (n_tile >= n_tiles) return;
        exp_id  = idmap.tile_exp[n_tile];
        n_valid = idmap.tile_cnt[n_tile];
    } else {
        n_start = n_tile * BN;
        if (n_start >= N) return;
        n_valid = min(BN, N - n_start);
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1; // 0..3 -> 2 M-slabs per warp
    const int wn   = warp & 1;  // 0..1 -> WN_TILES*8 tokens per warp
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const uint8_t * exp_base   = (const uint8_t *) w_data + ((USE_ID && exp_id >= 0) ? (size_t) exp_id * exp_w_stride_bytes : 0u);
    const size_t    slab_bytes = (size_t) n_units * S4G64_UNIT_BYTES;
    const int       load_slab  = m_slab_base + warp;
    const bool      load_valid = (load_slab < n_slabs_m) && (!USE_ID || exp_id >= 0);
    const uint8_t * load_w_ptr = exp_base + (size_t) min(load_slab, n_slabs_m - 1) * slab_bytes;
    const int       s_loc_d    = tid >> 1;
    const int       h8_d       = tid & 1;
    const bool      d_valid    = (tid < 16) && (m_slab_base + s_loc_d < n_slabs_m) && (!USE_ID || exp_id >= 0);
    const uint8_t * load_d_ptr = exp_base + (size_t) min(m_slab_base + s_loc_d, n_slabs_m - 1) * slab_bytes;

    __shared__ StageSmem sm[STAGES];
    __shared__ int       tok_act[USE_ID ? BN : 1];
    __shared__ int       s_tile_off;
    __shared__ int       s_n_valid;

    if constexpr (USE_ID) {
        const int tile_off_init = idmap.tile_off[n_tile];
        if (tid == 0) {
            s_tile_off = tile_off_init;
            s_n_valid  = n_valid;
        }
        if (tid < BN) {
            tok_act[tid] = (tid < n_valid) ? idmap.pair_act[tile_off_init + tid] : -1;
        }
        __syncthreads();
    }

    const uint32_t     sm_base_s   = (uint32_t) __cvta_generic_to_shared(&sm[0]);
    constexpr uint32_t STAGE_BYTES = (uint32_t) sizeof(StageSmem);
    constexpr uint32_t W_OFF       = (uint32_t) offsetof(StageSmem, w);
    constexpr uint32_t XQ_OFF      = (uint32_t) offsetof(StageSmem, xq);
    constexpr uint32_t XS_OFF      = (uint32_t) offsetof(StageSmem, xs);
    const uint64_t     w_policy    = L2_EF ? s4g64_l2_evict_first() : 0ull;

    auto issue_stage = [&](int s, int u) {
        const uint32_t st_s = sm_base_s + (uint32_t) s * STAGE_BYTES;
        if constexpr (USE_ID) {
            if (load_valid) {
                const uint32_t  dst_w = st_s + W_OFF + (uint32_t) (warp * (int) sizeof(S4g64SmemUnit));
                const uint8_t * src_u = load_w_ptr + (size_t) u * S4G64_UNIT_BYTES;
                if (lane < 2) {
                    s4g64_cp_async16_stream_addr<L2_EF, false>(
                        dst_w + (uint32_t) (lane * 16), ((const uint4 *) src_u) + lane, w_policy);
                }
                s4g64_cp_async16_stream_addr<L2_EF, true>(
                    dst_w + (uint32_t) (S4G64_SCALE_BYTES + lane * 16),
                    ((const uint4 *) (src_u + S4G64_SCALE_BYTES)) + lane, w_policy);
            }
        } else {
            if (load_valid) {
                const uint32_t dst_q = st_s + W_OFF + (uint32_t) (warp * (int) sizeof(S4g64SmemUnit) + S4G64_SCALE_BYTES + lane * 16);
                const void *   src_q = ((const uint4 *) (load_w_ptr + (size_t) u * S4G64_UNIT_BYTES + S4G64_SCALE_BYTES)) + lane;
                s4g64_cp_async16_stream_addr<L2_EF, true>(dst_q, src_q, w_policy);
            }
            if (d_valid) {
                const uint32_t dst_d = st_s + W_OFF + (uint32_t) (s_loc_d * (int) sizeof(S4g64SmemUnit) + h8_d * 16);
                const void *   src_d = ((const uint4 *) (load_d_ptr + (size_t) u * S4G64_UNIT_BYTES)) + h8_d;
                s4g64_cp_async16_stream_addr<L2_EF, false>(dst_d, src_d, w_policy);
            }
        }
        constexpr int N_X_PASS = (BN == 64) ? 1 : 2;
#pragma unroll
        for (int pass = 0; pass < N_X_PASS; ++pass) {
            const int idx   = pass * 256 + tid;
            const int tok   = idx >> 2;
            const int c16   = idx & 3;
            const int act   = USE_ID ? tok_act[tok] : ((tok < n_valid) ? (n_start + tok) : -1);
            if constexpr (DEEP) {
                const int      c16_p = s4g64_pf_xq_c16_swiz(tok, c16);
                const uint32_t dst_x = st_s + XQ_OFF + (uint32_t) (tok * X_STRIDE + c16_p * 16);
                const void *   src_p = (act >= 0) ? (x_q + (size_t) act * K + (size_t) u * 64 + c16 * 16) : x_q;
                s4g64_cp_async16_src_addr(dst_x, src_p, (act >= 0) ? 16 : 0);
            } else {
                if (act >= 0) {
                    const int8_t * src_p = x_q + (size_t) act * K + (size_t) u * 64 + c16 * 16;
                    const uint32_t dst_x = st_s + XQ_OFF + (uint32_t) (tok * X_STRIDE + c16 * 16);
                    s4g64_cp_async16_addr(dst_x, src_p);
                } else {
                    *reinterpret_cast<uint4 *>(&sm[s].xq[tok][c16 * 16]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        if (tid < BN) {
            const int act = USE_ID ? tok_act[tid] : ((tid < n_valid) ? (n_start + tid) : -1);
            if constexpr (DEEP) {
                const void *   src_xs = (act >= 0) ? (xs + (size_t) u * xs_stride + act) : xs;
                const uint32_t dst_xs = st_s + XS_OFF + (uint32_t) (tid * (int) sizeof(float));
                s4g64_cp_async4_ca_addr(dst_xs, src_xs, (act >= 0) ? 4 : 0);
            } else {
                sm[s].xs[tid] = (act >= 0) ? __ldg(&xs[(size_t) u * xs_stride + act]) : 0.0f;
            }
        }
        s4g64_cp_async_commit();
    };

    float acc[2][WN_TILES][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int nt = 0; nt < WN_TILES; ++nt) {
            acc[m][nt][0] = acc[m][nt][1] = acc[m][nt][2] = acc[m][nt][3] = 0.0f;
        }
    }

    const int      m_idx     = lane >> 3;
    const int      r8        = lane & 7;
    const int      nt_local  = m_idx >> 1;
    const int      ch        = m_idx & 1;
    const int      x_row     = wn * (BN / 2) + nt_local * 8 + r8;
    const int      x_c16     = DEEP ? s4g64_pf_xq_c16_swiz(x_row, ch) : ch;
    const uint32_t x_ldm_off = (uint32_t) (x_row * X_STRIDE + x_c16 * 16);
    const int      tb_base   = wn * (BN / 2) + t * 2;

    auto compute_stage = [&](int cur) {
        const uint32_t st_cur_s = sm_base_s + (uint32_t) cur * STAGE_BYTES;
        const uint32_t xq_sm_s  = st_cur_s + XQ_OFF;

        if constexpr (BN == 64 || (!USE_ID && !DEEP)) {
            // Unpack both weight slabs (m=0, 1) and FP16 scale pairs ONCE per K=64 unit
            // (eliminates 4x/2x redundant unpack) and load each x pair ONCE via ldmatrix.x4 (0 spills).
            uint32_t t0_cur[4], t1_cur[4];
            if constexpr (DEEP && BN == 64) {
                s4g64_ldmatrix_x4_addr(t0_cur, xq_sm_s + x_ldm_off);
                s4g64_ldmatrix_x4_addr(t1_cur, xq_sm_s + (x_ldm_off ^ 32u));
            }

            uint32_t a_h0[2][4];
            uint32_t a_h1[2][4];
            half2    d_h2[2];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int        ws = wm * 2 + m;
                const uint32_t * qp = sm[cur].w[ws].q[0];
                s4g64_unpack_s4_to_s8(qp[0 * 32 + lane], a_h0[m][0], a_h0[m][2]);
                s4g64_unpack_s4_to_s8(qp[1 * 32 + lane], a_h0[m][1], a_h0[m][3]);
                s4g64_unpack_s4_to_s8(qp[2 * 32 + lane], a_h1[m][0], a_h1[m][2]);
                s4g64_unpack_s4_to_s8(qp[3 * 32 + lane], a_h1[m][1], a_h1[m][3]);
                d_h2[m] = __halves2half2(
                    __ushort_as_half(sm[cur].w[ws].d[g]),
                    __ushort_as_half(sm[cur].w[ws].d[g + 8]));
            }

            if constexpr (DEEP && BN == 64) {
                // Double-buffer ldmatrix.x4 across the two N-pairs to overlap SMEM load latency with IMMA+epilogue.
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t t0_nxt[4], t1_nxt[4];
                    if (np == 0) {
                        const uint32_t q_nxt = x_ldm_off + (uint32_t) (16 * X_STRIDE);
                        s4g64_ldmatrix_x4_addr(t0_nxt, xq_sm_s + q_nxt);
                        s4g64_ldmatrix_x4_addr(t1_nxt, xq_sm_s + (q_nxt ^ 32u));
                    }

                    const int tb0 = tb_base + np * 16;
                    const int tb1 = tb0 + 8;
                    const float sx00 = sm[cur].xs[tb0];
                    const float sx01 = sm[cur].xs[tb0 + 1];
                    const float sx10 = sm[cur].xs[tb1];
                    const float sx11 = sm[cur].xs[tb1 + 1];

                    const uint32_t b00[2] = { t0_cur[0], t0_cur[1] };
                    const uint32_t b01[2] = { t0_cur[2], t0_cur[3] };
                    const uint32_t b10[2] = { t1_cur[0], t1_cur[1] };
                    const uint32_t b11[2] = { t1_cur[2], t1_cur[3] };

#pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        int32_t id0[4] = { 0, 0, 0, 0 };
                        int32_t id1[4] = { 0, 0, 0, 0 };

                        s4g64_mma_m16n8k32_s8(id0, a_h0[m], b00, id0);
                        s4g64_mma_m16n8k32_s8(id1, a_h0[m], b01, id1);
                        s4g64_mma_m16n8k32_s8(id0, a_h1[m], b10, id0);
                        s4g64_mma_m16n8k32_s8(id1, a_h1[m], b11, id1);

                        const float2 sw = __half22float2(d_h2[m]);
                        s4g64_epilogue_i2fp_mma(id0, sw.x, sw.y, sx00, sx01, acc[m][np * 2 + 0]);
                        s4g64_epilogue_i2fp_mma(id1, sw.x, sw.y, sx10, sx11, acc[m][np * 2 + 1]);
                    }
                    if (np == 0) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            t0_cur[i] = t0_nxt[i];
                            t1_cur[i] = t1_nxt[i];
                        }
                    }
                }
            } else {
#pragma unroll
                for (int np = 0; np < WN_TILES / 2; ++np) {
                    const uint32_t q_np = x_ldm_off + (uint32_t) (np * 16 * X_STRIDE);
                    const uint32_t xp0  = xq_sm_s + q_np;
                    const uint32_t xp1  = DEEP ? (xq_sm_s + (q_np ^ 32u)) : (xp0 + 32u);
                    uint32_t t0[4], t1[4];
                    s4g64_ldmatrix_x4_addr(t0, xp0);
                    s4g64_ldmatrix_x4_addr(t1, xp1);

                    const int tb0 = tb_base + np * 16;
                    const int tb1 = tb0 + 8;
                    const float sx00 = sm[cur].xs[tb0];
                    const float sx01 = sm[cur].xs[tb0 + 1];
                    const float sx10 = sm[cur].xs[tb1];
                    const float sx11 = sm[cur].xs[tb1 + 1];

                    const uint32_t b00[2] = { t0[0], t0[1] };
                    const uint32_t b01[2] = { t0[2], t0[3] };
                    const uint32_t b10[2] = { t1[0], t1[1] };
                    const uint32_t b11[2] = { t1[2], t1[3] };

#pragma unroll
                    for (int m = 0; m < 2; ++m) {
                        int32_t id0[4] = { 0, 0, 0, 0 };
                        int32_t id1[4] = { 0, 0, 0, 0 };

                        s4g64_mma_m16n8k32_s8(id0, a_h0[m], b00, id0);
                        s4g64_mma_m16n8k32_s8(id1, a_h0[m], b01, id1);
                        s4g64_mma_m16n8k32_s8(id0, a_h1[m], b10, id0);
                        s4g64_mma_m16n8k32_s8(id1, a_h1[m], b11, id1);

                        const float2 sw = __half22float2(d_h2[m]);
                        s4g64_epilogue_i2fp_mma(id0, sw.x, sw.y, sx00, sx01, acc[m][np * 2 + 0]);
                        s4g64_epilogue_i2fp_mma(id1, sw.x, sw.y, sx10, sx11, acc[m][np * 2 + 1]);
                    }
                }
            }
        } else {
            // BN=128 USE_ID (64 acc regs): m-outer / np-inner unpacks each weight slab & FP16 scale ONCE per
            // K=64 unit (4x fewer unpacks & scale conversions). Volatile SMEM read of xs prevents ptxas
            // from CSE-hoisting all 16 sx floats across m=0..1, keeping live regs well under 128 (0 spills).
            const volatile float * xs_sm = sm[cur].xs;
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int                 ws = wm * 2 + m;
                const volatile uint32_t * qp = sm[cur].w[ws].q[0];
                uint32_t a_h0[4], a_h1[4];
                s4g64_unpack_s4_to_s8(qp[0 * 32 + lane], a_h0[0], a_h0[2]);
                s4g64_unpack_s4_to_s8(qp[1 * 32 + lane], a_h0[1], a_h0[3]);
                s4g64_unpack_s4_to_s8(qp[2 * 32 + lane], a_h1[0], a_h1[2]);
                s4g64_unpack_s4_to_s8(qp[3 * 32 + lane], a_h1[1], a_h1[3]);
                const volatile uint16_t * dp = sm[cur].w[ws].d;
                const half2 d_h2 = __halves2half2(__ushort_as_half(dp[g]), __ushort_as_half(dp[g + 8]));

#pragma unroll
                for (int np = 0; np < WN_TILES / 2; ++np) {
                    const uint32_t q_np = x_ldm_off + (uint32_t) (np * 16 * X_STRIDE);
                    const uint32_t xp0  = xq_sm_s + q_np;
                    const uint32_t xp1  = DEEP ? (xq_sm_s + (q_np ^ 32u)) : (xp0 + 32u);
                    int32_t id0[4] = { 0, 0, 0, 0 };
                    int32_t id1[4] = { 0, 0, 0, 0 };

                    {
                        uint32_t t0[4];
                        s4g64_ldmatrix_x4_addr(t0, xp0);
                        const uint32_t b00[2] = { t0[0], t0[1] };
                        const uint32_t b01[2] = { t0[2], t0[3] };
                        s4g64_mma_m16n8k32_s8(id0, a_h0, b00, id0);
                        s4g64_mma_m16n8k32_s8(id1, a_h0, b01, id1);
                    }
                    {
                        uint32_t t1[4];
                        s4g64_ldmatrix_x4_addr(t1, xp1);
                        const uint32_t b10[2] = { t1[0], t1[1] };
                        const uint32_t b11[2] = { t1[2], t1[3] };
                        s4g64_mma_m16n8k32_s8(id0, a_h1, b10, id0);
                        s4g64_mma_m16n8k32_s8(id1, a_h1, b11, id1);
                    }

                    const float2 sw = __half22float2(d_h2);
                    const int tb0 = tb_base + np * 16;
                    s4g64_epilogue_i2fp_mma(id0, sw.x, sw.y, xs_sm[tb0], xs_sm[tb0 + 1], acc[m][np * 2 + 0]);
                    s4g64_epilogue_i2fp_mma(id1, sw.x, sw.y, xs_sm[tb0 + 8], xs_sm[tb0 + 9], acc[m][np * 2 + 1]);
                }
            }
        }
    };

    if (!USE_ID || exp_id >= 0) {
        if constexpr (DEEP) {
            constexpr int S = STAGES;
            // Prologue: issue up to S-1 stages (slot S-1 stays free for iteration u=0).
#pragma unroll
            for (int p = 0; p < S - 1; ++p) {
                if (p < n_units) {
                    issue_stage(p, p);
                }
            }
            if (n_units > 0) {
                if (n_units >= S - 1) {
                    s4g64_cp_async_wait<S - 2>();
                } else {
                    s4g64_cp_async_wait<0>();
                }
                __syncthreads();
            }

            // Steady state (not unrolled to prevent cross-stage CSE register bloat & spills):
            // single __syncthreads() per K=64 unit (half the legacy barriers).
            // Iteration issues stage (u + S - 1) into free slot (u - 1) % S before compute(cur),
            // then waits <S - 2> so stage (u + 1) completes during compute.
            int u = 0;
            int cur = 0;
            int next_s = S - 1;
#pragma unroll 1
            for (; u + S - 1 < n_units; ++u) {
                issue_stage(next_s, u + S - 1);
                compute_stage(cur);
                s4g64_cp_async_wait<S - 2>();
                __syncthreads();
                next_s = cur;
                cur = (cur + 1 == S) ? 0 : (cur + 1);
            }
            // Tail: drain remaining S - 2 (or fewer) prefetched stages with no extra barriers.
#pragma unroll 1
            for (; u < n_units; ++u) {
                compute_stage(cur);
                if (u + 1 < n_units) {
                    s4g64_cp_async_wait<0>();
                    __syncthreads();
                }
                cur = (cur + 1 == S) ? 0 : (cur + 1);
            }
        } else if constexpr (STAGES == 3) {
            if (n_units > 0) issue_stage(0, 0);
            if (n_units > 1) issue_stage(1, 1);
            int u = 0;
            for (; u + 5 < n_units; u += 3) {
                issue_stage(2, u + 2); s4g64_cp_async_wait<2>(); __syncthreads(); compute_stage(0); __syncthreads();
                issue_stage(0, u + 3); s4g64_cp_async_wait<2>(); __syncthreads(); compute_stage(1); __syncthreads();
                issue_stage(1, u + 4); s4g64_cp_async_wait<2>(); __syncthreads(); compute_stage(2); __syncthreads();
            }
            for (; u < n_units; ++u) {
                const int cur = u % 3;
                if (u + 2 < n_units) {
                    issue_stage((u + 2) % 3, u + 2);
                    s4g64_cp_async_wait<2>();
                } else if (u + 1 < n_units) {
                    s4g64_cp_async_wait<1>();
                } else {
                    s4g64_cp_async_wait<0>();
                }
                __syncthreads();
                compute_stage(cur);
                __syncthreads();
            }
        } else {
            if (n_units > 0) issue_stage(0, 0);
            int u = 0;
            for (; u + 3 < n_units; u += 2) {
                issue_stage(1, u + 1); s4g64_cp_async_wait<1>(); __syncthreads(); compute_stage(0); __syncthreads();
                issue_stage(0, u + 2); s4g64_cp_async_wait<1>(); __syncthreads(); compute_stage(1); __syncthreads();
            }
            for (; u < n_units; ++u) {
                const int cur = u & 1;
                if (u + 1 < n_units) {
                    issue_stage((u + 1) & 1, u + 1);
                    s4g64_cp_async_wait<1>();
                } else {
                    s4g64_cp_async_wait<0>();
                }
                __syncthreads();
                compute_stage(cur);
                __syncthreads();
            }
        }
    }

    const int tile_off_st = USE_ID ? s_tile_off : 0;
    const int n_valid_st  = USE_ID ? s_n_valid  : n_valid;

#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int s_abs = m_slab_base + wm * 2 + m;
        if (s_abs >= n_slabs_m) continue;
        const int row0 = s_abs * 16 + g;
        const int row1 = row0 + 8;
#pragma unroll
        for (int nt = 0; nt < WN_TILES; ++nt) {
            const int tok0 = wn * (BN / 2) + nt * 8 + 2 * t + 0;
            const int tok1 = tok0 + 1;
            const float o0 = (tensor_scale == 1.0f) ? acc[m][nt][0] : (acc[m][nt][0] * tensor_scale);
            const float o1 = (tensor_scale == 1.0f) ? acc[m][nt][1] : (acc[m][nt][1] * tensor_scale);
            const float o2 = (tensor_scale == 1.0f) ? acc[m][nt][2] : (acc[m][nt][2] * tensor_scale);
            const float o3 = (tensor_scale == 1.0f) ? acc[m][nt][3] : (acc[m][nt][3] * tensor_scale);
            if constexpr (USE_ID) {
                if (tok0 < n_valid_st) {
                    const int64_t off0 = idmap.pair_y[tile_off_st + tok0];
                    if (row0 < M) y_out[off0 + row0] = o0;
                    if (row1 < M) y_out[off0 + row1] = o2;
                }
                if (tok1 < n_valid_st) {
                    const int64_t off1 = idmap.pair_y[tile_off_st + tok1];
                    if (row0 < M) y_out[off1 + row0] = o1;
                    if (row1 < M) y_out[off1 + row1] = o3;
                }
            } else {
                if (tok0 < n_valid_st) {
                    const size_t col0 = (size_t) (n_start + tok0) * M;
                    if (row0 < M) y_out[col0 + row0] = o0;
                    if (row1 < M) y_out[col0 + row1] = o2;
                }
                if (tok1 < n_valid_st) {
                    const size_t col1 = (size_t) (n_start + tok1) * M;
                    if (row0 < M) y_out[col1 + row0] = o1;
                    if (row1 < M) y_out[col1 + row1] = o3;
                }
            }
        }
    }
}
