#pragma once

// K4: High-throughput 3-stage cp.async W4A8 prefill kernel (BM=128, BN=64, BK=64) for GGML_TYPE_S4G64.
// Supports both dense MUL_MAT and grouped-MoE MUL_MAT_ID with 0 SMEM bank conflicts,
// arbitrary token counts N (tail-safe), and 0 register spills.

#include "s4g64-decode.cuh"

template <bool USE_ID>
__global__ void __launch_bounds__(256, 2)
k_s4g64_w4a8_prefill_128x64(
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
    constexpr int STAGES   = 3;
    constexpr int BM       = 128;
    constexpr int BN       = 64;
    constexpr int NW_UNITS = BM / 16; // 8 slabs
    constexpr int X_STRIDE = 80;      // 80 B/tok -> 20 banks -> 0 bank conflicts on LDS.32

    const int n_units   = K >> 6;
    const int n_slabs_m = (M + 15) >> 4;
    const int m_slab_base = blockIdx.x * NW_UNITS;
    if (m_slab_base >= n_slabs_m) return;

    int tile_n = 0, exp_id = 0, n_start = 0, n_valid = 0, tile_off = 0;
    if constexpr (USE_ID) {
        const int n_tiles = idmap.hdr[0];
        tile_n = blockIdx.y;
        if (tile_n >= n_tiles) return;
        exp_id   = idmap.tile_exp[tile_n];
        tile_off = idmap.tile_off[tile_n];
        n_valid  = idmap.tile_cnt[tile_n];
    } else {
        tile_n  = blockIdx.y;
        n_start = tile_n * BN;
        if (n_start >= N) return;
        n_valid = min(BN, N - n_start);
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1; // 0..3 -> 2 M-slabs per warp
    const int wn   = warp & 1;  // 0..1 -> 4 n8 tiles (32 tokens) per warp
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const uint8_t * exp_base = (const uint8_t *) w_data + ((USE_ID && exp_id >= 0) ? (size_t) exp_id * exp_w_stride_bytes : 0u);
    const size_t    slab_bytes = (size_t) n_units * S4G64_UNIT_BYTES;
    const int       load_slab  = m_slab_base + warp;
    const bool      load_valid = (load_slab < n_slabs_m);
    const uint8_t * load_ptr   = exp_base + (size_t) min(load_slab, n_slabs_m - 1) * slab_bytes;

    struct __align__(16) SmemPf {
        S4g64SmemUnit w[STAGES][NW_UNITS];
        int8_t        xq[STAGES][BN][X_STRIDE];
        float         xs[STAGES][BN];
    };
    __shared__ SmemPf sm;
    __shared__ int    tok_act[BN];

    if (tid < BN) {
        tok_act[tid] = (tid < n_valid) ? (USE_ID ? idmap.pair_act[tile_off + tid] : (n_start + tid)) : -1;
    }
    __syncthreads();

    const int x_tok = tid >> 2; // 0..63
    const int x_c16 = tid & 3;  // 0..3
    const int x_act = tok_act[x_tok];
    const bool x_pred = (x_act >= 0);

    auto issue_stage = [&](int stage, int u) {
        if (load_valid && (!USE_ID || exp_id >= 0)) {
            s4g64_warp_cp_async_unit(&sm.w[stage][warp], load_ptr + (size_t) u * S4G64_UNIT_BYTES, lane);
        }
        const int8_t * src_p = x_pred ? (x_q + (size_t) x_act * K + (size_t) u * 64 + x_c16 * 16) : x_q;
        s4g64_cp_async16(&sm.xq[stage][x_tok][x_c16 * 16], src_p, x_pred);
        if (tid < BN) {
            const int act = tok_act[tid];
            sm.xs[stage][tid] = (act >= 0) ? __ldg(&xs[(size_t) u * xs_stride + act]) : 0.0f;
        }
        s4g64_cp_async_commit();
    };

    float acc[2][4][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            acc[m][nt][0] = acc[m][nt][1] = acc[m][nt][2] = acc[m][nt][3] = 0.0f;

    if (!USE_ID || exp_id >= 0) {
        const int preload = min(STAGES - 1, n_units);
        for (int p = 0; p < preload; ++p) {
            issue_stage(p, p);
        }

        for (int u = 0; u < n_units; ++u) {
            if (u + preload < n_units) {
                issue_stage((u + preload) % STAGES, u + preload);
                s4g64_cp_async_wait<STAGES - 1>();
            } else {
                s4g64_cp_async_wait<0>();
            }
            __syncthreads();

            const int cur = u % STAGES;
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                const int ws = wm * 2 + m;
                if (m_slab_base + ws < n_slabs_m) {
                    const float s0 = __half2float(__ushort_as_half(sm.w[cur][ws].d[g]));
                    const float s1 = __half2float(__ushort_as_half(sm.w[cur][ws].d[g + 8]));

                    int c[4][4];
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        c[nt][0] = S4G64_I2F_BIAS_I;
                        c[nt][1] = S4G64_I2F_BIAS_I;
                        c[nt][2] = S4G64_I2F_BIAS_I;
                        c[nt][3] = S4G64_I2F_BIAS_I;
                    }

#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        uint32_t a[4];
                        s4g64_unpack_s4_to_s8(sm.w[cur][ws].q[2 * h + 0][lane], a[0], a[2]);
                        s4g64_unpack_s4_to_s8(sm.w[cur][ws].q[2 * h + 1][lane], a[1], a[3]);
                        const int k0 = h * 32 + 4 * t;
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            const int tok = wn * 32 + nt * 8 + g;
                            uint32_t b[2];
                            b[0] = *reinterpret_cast<const uint32_t *>(&sm.xq[cur][tok][k0]);
                            b[1] = *reinterpret_cast<const uint32_t *>(&sm.xq[cur][tok][k0 + 16]);
                            s4g64_mma_m16n8k32_s8(c[nt], a, b, c[nt]);
                        }
                    }

#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const float sx0 = sm.xs[cur][wn * 32 + nt * 8 + 2 * t + 0];
                        const float sx1 = sm.xs[cur][wn * 32 + nt * 8 + 2 * t + 1];
                        s4g64_epilogue_magic_c_mma(c[nt], s0, s1, sx0, sx1, acc[m][nt]);
                    }
                }
            }
            __syncthreads();
        }
    }

#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int s_abs = m_slab_base + wm * 2 + m;
        if (s_abs >= n_slabs_m) continue;
        const int row0 = s_abs * 16 + g;
        const int row1 = row0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int tok0 = wn * 32 + nt * 8 + 2 * t + 0;
            const int tok1 = wn * 32 + nt * 8 + 2 * t + 1;
            const float o0 = (tensor_scale == 1.0f) ? acc[m][nt][0] : (acc[m][nt][0] * tensor_scale);
            const float o1 = (tensor_scale == 1.0f) ? acc[m][nt][1] : (acc[m][nt][1] * tensor_scale);
            const float o2 = (tensor_scale == 1.0f) ? acc[m][nt][2] : (acc[m][nt][2] * tensor_scale);
            const float o3 = (tensor_scale == 1.0f) ? acc[m][nt][3] : (acc[m][nt][3] * tensor_scale);
            if constexpr (USE_ID) {
                if (tok0 < n_valid) {
                    const int64_t off0 = idmap.pair_y[tile_off + tok0];
                    if (row0 < M) y_out[off0 + row0] = o0;
                    if (row1 < M) y_out[off0 + row1] = o2;
                }
                if (tok1 < n_valid) {
                    const int64_t off1 = idmap.pair_y[tile_off + tok1];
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
