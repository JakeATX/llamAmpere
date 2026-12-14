#pragma once

// K4: High-throughput zero-spill cp.async W4A8 prefill kernel for GGML_TYPE_S4G64.
// Supports BN=64 (3-stage, 29.2 KB SMEM) and BN=128 (2-stage, 30.2 KB SMEM),
// np-outer / m-inner register reuse (halves LDSM traffic), arbitrary N tail safety,
// dense MUL_MAT and grouped-MoE MUL_MAT_ID, and zero register spills.

#include "s4g64-decode.cuh"

#include <stddef.h>

template <int BN, int STAGES, bool USE_ID>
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
        float          tensor_scale) {
    static_assert(BN == 64 || BN == 128, "BN must be 64 or 128");
    static_assert(STAGES == 2 || STAGES == 3, "STAGES must be 2 or 3");

    constexpr int BM       = 128;
    constexpr int NW_UNITS = BM / 16;          // 8 slabs
    constexpr int WN_TILES = (BN / 2) / 8;     // 4 (BN=64) or 8 (BN=128)
    constexpr int X_STRIDE = 80;               // 80 B/tok -> 20 banks -> 0 bank conflicts on ldmatrix.x4

    const int n_units     = K >> 6;
    const int n_slabs_m   = (M + 15) >> 4;
    const int m_slab_base = blockIdx.x * NW_UNITS;
    if (m_slab_base >= n_slabs_m) return;

    int exp_id = 0, n_start = 0, n_valid = 0;
    if constexpr (USE_ID) {
        const int n_tiles = idmap.hdr[0];
        const int tile_n  = blockIdx.y;
        if (tile_n >= n_tiles) return;
        exp_id  = idmap.tile_exp[tile_n];
        n_valid = idmap.tile_cnt[tile_n];
    } else {
        n_start = blockIdx.y * BN;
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

    struct __align__(16) StageSmem {
        S4g64SmemUnit w[NW_UNITS];
        int8_t        xq[BN][X_STRIDE];
        float         xs[BN];
    };
    __shared__ StageSmem sm[STAGES];
    __shared__ int       tok_act[USE_ID ? BN : 1];
    __shared__ int       s_tile_off;

    if constexpr (USE_ID) {
        const int tile_off_init = idmap.tile_off[blockIdx.y];
        if (tid == 0) {
            s_tile_off = tile_off_init;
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
    const uint64_t     w_policy    = s4g64_l2_evict_first();

    auto issue_stage = [&](int s, int u) {
        const uint32_t st_s = sm_base_s + (uint32_t) s * STAGE_BYTES;
        if (load_valid) {
            const uint32_t dst_q = st_s + W_OFF + (uint32_t) (warp * (int) sizeof(S4g64SmemUnit) + S4G64_SCALE_BYTES + lane * 16);
            const void *   src_q = ((const uint4 *) (load_w_ptr + (size_t) u * S4G64_UNIT_BYTES + S4G64_SCALE_BYTES)) + lane;
            s4g64_cp_async16_l2_addr(dst_q, src_q, w_policy);
        }
        if (d_valid) {
            const uint32_t dst_d = st_s + W_OFF + (uint32_t) (s_loc_d * (int) sizeof(S4g64SmemUnit) + h8_d * 16);
            const void *   src_d = ((const uint4 *) (load_d_ptr + (size_t) u * S4G64_UNIT_BYTES)) + h8_d;
            s4g64_cp_async16_l2_addr(dst_d, src_d, w_policy);
        }
        constexpr int N_X_PASS = (BN == 64) ? 1 : 2;
#pragma unroll
        for (int pass = 0; pass < N_X_PASS; ++pass) {
            const int idx  = pass * 256 + tid;
            const int tok  = idx >> 2;
            const int c16  = idx & 3;
            const int act  = USE_ID ? ((tok < n_valid) ? tok_act[tok] : -1) : ((tok < n_valid) ? (n_start + tok) : -1);
            if (act >= 0) {
                const int8_t * src_p = x_q + (size_t) act * K + (size_t) u * 64 + c16 * 16;
                const uint32_t dst_x = st_s + XQ_OFF + (uint32_t) (tok * X_STRIDE + c16 * 16);
                s4g64_cp_async16_addr(dst_x, src_p);
            } else {
                *reinterpret_cast<uint4 *>(&sm[s].xq[tok][c16 * 16]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < BN) {
            const int act = USE_ID ? ((tid < n_valid) ? tok_act[tid] : -1) : ((tid < n_valid) ? (n_start + tid) : -1);
            sm[s].xs[tid] = (act >= 0) ? __ldg(&xs[(size_t) u * xs_stride + act]) : 0.0f;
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

    const int m_idx    = lane >> 3;
    const int r8       = lane & 7;
    const int nt_local = m_idx >> 1;
    const int ch       = m_idx & 1;

    auto compute_stage = [&](int cur) {
        const uint32_t x_sm_s = sm_base_s + (uint32_t) cur * STAGE_BYTES + XQ_OFF;
#pragma unroll
        for (int np = 0; np < WN_TILES / 2; ++np) {
            const int r = wn * (BN / 2) + (np * 2 + nt_local) * 8 + r8;
            uint32_t t0[4], t1[4];
            s4g64_ldmatrix_x4_addr(t0, x_sm_s + (uint32_t) (r * X_STRIDE + (0 + ch) * 16));
            s4g64_ldmatrix_x4_addr(t1, x_sm_s + (uint32_t) (r * X_STRIDE + (2 + ch) * 16));

            const int tb0 = wn * (BN / 2) + (np * 2 + 0) * 8 + t * 2;
            const int tb1 = tb0 + 8;
            const float sx00 = sm[cur].xs[tb0];
            const float sx01 = sm[cur].xs[tb0 + 1];
            const float sx10 = sm[cur].xs[tb1];
            const float sx11 = sm[cur].xs[tb1 + 1];
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int        ws = wm * 2 + m;
                const uint32_t * qp = sm[cur].w[ws].q[0];
                uint32_t a_h[4];
                int32_t id0[4] = { 0, 0, 0, 0 };
                int32_t id1[4] = { 0, 0, 0, 0 };

                s4g64_unpack_s4_to_s8(qp[0 * 32 + lane], a_h[0], a_h[2]);
                s4g64_unpack_s4_to_s8(qp[1 * 32 + lane], a_h[1], a_h[3]);
                const uint32_t b00[2] = { t0[0], t0[1] };
                const uint32_t b01[2] = { t0[2], t0[3] };
                s4g64_mma_m16n8k32_s8(id0, a_h, b00, id0);
                s4g64_mma_m16n8k32_s8(id1, a_h, b01, id1);

                s4g64_unpack_s4_to_s8(qp[2 * 32 + lane], a_h[0], a_h[2]);
                s4g64_unpack_s4_to_s8(qp[3 * 32 + lane], a_h[1], a_h[3]);
                const uint32_t b10[2] = { t1[0], t1[1] };
                const uint32_t b11[2] = { t1[2], t1[3] };
                s4g64_mma_m16n8k32_s8(id0, a_h, b10, id0);
                s4g64_mma_m16n8k32_s8(id1, a_h, b11, id1);

                const float s0 = __half2float(__ushort_as_half(sm[cur].w[ws].d[g]));
                const float s1 = __half2float(__ushort_as_half(sm[cur].w[ws].d[g + 8]));
                s4g64_epilogue_i2fp_mma(id0, s0, s1, sx00, sx01, acc[m][np * 2 + 0]);
                s4g64_epilogue_i2fp_mma(id1, s0, s1, sx10, sx11, acc[m][np * 2 + 1]);
            }
        }
    };

    if (!USE_ID || exp_id >= 0) {
        if constexpr (STAGES == 3) {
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
                if (tok0 < n_valid) {
                    const int64_t off0 = idmap.pair_y[tile_off_st + tok0];
                    if (row0 < M) y_out[off0 + row0] = o0;
                    if (row1 < M) y_out[off0 + row1] = o2;
                }
                if (tok1 < n_valid) {
                    const int64_t off1 = idmap.pair_y[tile_off_st + tok1];
                    if (row0 < M) y_out[off1 + row0] = o1;
                    if (row1 < M) y_out[off1 + row1] = o3;
                }
            } else {
                if (tok0 < n_valid) {
                    const size_t col0 = (size_t) (n_start + tok0) * M;
                    if (row0 < M) y_out[col0 + row0] = o0;
                    if (row1 < M) y_out[col0 + row1] = o2;
                }
                if (tok1 < n_valid) {
                    const size_t col1 = (size_t) (n_start + tok1) * M;
                    if (row0 < M) y_out[col1 + row0] = o1;
                    if (row1 < M) y_out[col1 + row1] = o3;
                }
            }
        }
    }
}
