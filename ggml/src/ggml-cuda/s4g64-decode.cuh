#pragma once

// K2 + K3 + W4A16: Production SMEM-staged decode, verify, and grouped-MoE kernels for GGML_TYPE_S4G64.
// Uses unified 544 B [d[16] | q[4][32]] units, cp.async double-buffering, zero bank conflicts,
// and exact IMMA.16832.S8 (W4A8 default) + HMMA.16816.F32.F16 (W4A16 fallback) + optional IMMA.16864.S4 (G2 parity).

#include "s4g64-common.cuh"

// Metadata descriptor for grouped-MoE (MUL_MAT_ID) execution, matching ai8h-coop128 / moe patterns.
struct S4g64IdMap {
    int *     hdr;       // [0] = n_tiles, [1] = n_active_experts
    int *     tile_exp;  // [max_tiles]
    int *     tile_off;  // [max_tiles]
    int *     tile_cnt;  // [max_tiles]
    int *     pair_act;  // [n_routes] source activation column index (0 .. act_cols-1)
    int64_t * pair_y;    // [n_routes] linear element offset in output dst (in floats, divide by M for col)
};

static inline size_t s4g64_idmap_ints(int max_tiles, int n_routes) {
    return (size_t) (2 + 3 * max_tiles + n_routes + 4 + 2 * n_routes);
}

// Device helper: bucket sorted MoE routes into expert tiles of width BN (with zero host sync).
static __global__ void k_s4g64_ids_helper(
        const char * __restrict__ ids_data,
        int64_t      ids_nb0,
        int64_t      ids_nb1,
        int          n_ids,
        int          n_tok,
        int          ne11,
        int          n_exp,
        int          bn,
        int64_t      y_nb1_f32,
        int64_t      y_nb2_f32,
        S4g64IdMap   idmap) {
    // sm layout: cnt[n_exp + 1] (index n_exp = invalid/out-of-range routes), off[n_exp + 2]
    extern __shared__ int sm[];
    int * cnt = sm;
    int * off = sm + (n_exp + 1);

    const int tid = threadIdx.x;
    for (int e = tid; e <= n_exp + 1; e += blockDim.x) {
        cnt[e] = 0;
    }
    __syncthreads();

    const int n_routes = n_ids * n_tok;
    for (int r = tid; r < n_routes; r += blockDim.x) {
        const int ii = r % n_ids;
        const int it = r / n_ids;
        const int e  = *(const int *) (ids_data + (size_t) ii * ids_nb0 + (size_t) it * ids_nb1);
        const int bucket = (e >= 0 && e < n_exp) ? e : n_exp;
        atomicAdd(&cnt[bucket], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        int n_tiles = 0;
        int n_active = 0;
        for (int e = 0; e <= n_exp; ++e) {
            off[e] = acc;
            const int ce = cnt[e];
            acc += ce;
            if (ce > 0) {
                if (e < n_exp) ++n_active;
                const int exp_tag = (e < n_exp) ? e : -1;
                for (int bo = 0; bo < ce; bo += bn) {
                    idmap.tile_exp[n_tiles] = exp_tag;
                    idmap.tile_off[n_tiles] = off[e] + bo;
                    idmap.tile_cnt[n_tiles] = min(bn, ce - bo);
                    ++n_tiles;
                }
            }
            cnt[e] = off[e]; // reuse cnt as write cursor
        }
        off[n_exp + 1] = acc;
        idmap.hdr[0]   = n_tiles;
        idmap.hdr[1]   = n_active;
    }
    __syncthreads();

    // Note: deterministic route ordering within an expert bucket not required for GEMM independence
    // because each (route) maps to a distinct pair_act and distinct output slot pair_y.
    // Still, single-thread prefix or atomic cursor is fast for small T<=64; keep sequential on thread 0
    // when n_routes <= 256 so route order inside every expert tile is 100% deterministic!
    if (n_routes <= 256) {
        if (tid == 0) {
            for (int r = 0; r < n_routes; ++r) {
                const int ii = r % n_ids;
                const int it = r / n_ids;
                const int e  = *(const int *) (ids_data + (size_t) ii * ids_nb0 + (size_t) it * ids_nb1);
                const int bucket = (e >= 0 && e < n_exp) ? e : n_exp;
                const int pos = cnt[bucket]++;
                const int i11 = ii % ne11;
                idmap.pair_act[pos] = (e >= 0 && e < n_exp) ? (it * ne11 + i11) : -1;
                idmap.pair_y[pos]   = (int64_t) ii * y_nb1_f32 + (int64_t) it * y_nb2_f32;
            }
        }
    } else {
        for (int r = tid; r < n_routes; r += blockDim.x) {
            const int ii = r % n_ids;
            const int it = r / n_ids;
            const int e  = *(const int *) (ids_data + (size_t) ii * ids_nb0 + (size_t) it * ids_nb1);
            const int bucket = (e >= 0 && e < n_exp) ? e : n_exp;
            const int pos = atomicAdd(&cnt[bucket], 1);
            const int i11 = ii % ne11;
            idmap.pair_act[pos] = (e >= 0 && e < n_exp) ? (it * ne11 + i11) : -1;
            idmap.pair_y[pos]   = (int64_t) ii * y_nb1_f32 + (int64_t) it * y_nb2_f32;
        }
    }
}

// K2/K3: W4A8 Decode & Verify kernel for T = 1..32 (WT = 1..4 eight-token tiles, single-pass over W)
//   - BM in {32, 64}: NW = BM / 16 warps per CTA (dense uses BM=64; MoE small-M uses BM=32 for high SM saturation)
//   - Activations staged ONCE in SMEM per CTA with stride 80 B (20 banks/tok -> 0 bank conflicts on LDS.32)
//   - Weights double-buffered per warp via cp.async.cg.16 into S4g64SmemUnit
//   - Deterministic Split-K supported (outputs written to y_part[sk, ...] when split_k > 1)
template <int BM, int WT, bool USE_ID>
__global__ void __launch_bounds__(32 * (BM / 16), 4)
k_s4g64_w4a8_decode(
        const void *  __restrict__ w_data,
        const int8_t * __restrict__ x_q,
        const float * __restrict__ xs,
        float *       __restrict__ y_out,
        int           M,
        int           K,
        int           N,
        int           xs_stride,
        int           split_k,
        int64_t       exp_w_stride_bytes,
        int64_t       y_part_stride,
        S4g64IdMap    idmap,
        float         tensor_scale) {
    static_assert(BM == 16 || BM == 32 || BM == 64, "BM must be 16, 32, or 64");
    static_assert(WT >= 1 && WT <= 4, "WT must be 1..4");

    constexpr int NW       = BM / 16;          // 2 or 4 warps
    constexpr int BN       = WT * 8;           // 8, 16, 24, 32
    constexpr int X_STRIDE = 80;               // 80 B/tok = 20 banks -> 0 bank conflicts on LDS.32

    const int tile_m = blockIdx.x;
    const int n_units = K >> 6;
    const int n_slabs_m = (M + 15) >> 4;
    const int m_slab_base = tile_m * NW;
    if (m_slab_base >= n_slabs_m) {
        return;
    }

    int sk_idx = 0;
    int tile_n = 0;
    int exp_id = 0;
    int n_start = 0;
    int n_valid = N;
    int tile_off = 0;

    if constexpr (USE_ID) {
        const int n_tiles = idmap.hdr[0];
        tile_n = blockIdx.y;
        if (tile_n >= n_tiles) {
            return;
        }
        sk_idx   = blockIdx.z;
        exp_id   = idmap.tile_exp[tile_n];
        tile_off = idmap.tile_off[tile_n];
        n_valid  = idmap.tile_cnt[tile_n];
    } else {
        const int grid_n = (N + BN - 1) / BN;
        const int yz     = blockIdx.y;
        tile_n  = yz % grid_n;
        sk_idx  = yz / grid_n;
        n_start = tile_n * BN;
        if (n_start >= N) {
            return;
        }
        n_valid = min(BN, N - n_start);
    }

    const int u_per_sk = (n_units + split_k - 1) / split_k;
    const int u_start  = sk_idx * u_per_sk;
    const int u_end    = min(n_units, u_start + u_per_sk);
    if (u_start >= u_end) {
        return;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2; // 0..7
    const int t    = lane & 3;  // 0..3

    const uint8_t * exp_base = (const uint8_t *) w_data + ((USE_ID && exp_id >= 0) ? (size_t) exp_id * exp_w_stride_bytes : 0u);
    const size_t    slab_bytes = (size_t) n_units * S4G64_UNIT_BYTES;
    const int       my_slab    = m_slab_base + warp;
    const bool      slab_valid = (my_slab < n_slabs_m);
    const uint8_t * my_slab_ptr = exp_base + (size_t) min(my_slab, n_slabs_m - 1) * slab_bytes;

    struct __align__(16) SmemLayout {
        S4g64SmemUnit w[2][NW];
        int8_t        xq[2][BN][X_STRIDE];
        float         xs[2][BN];
    };
    __shared__ SmemLayout sm;

    // Pre-resolve active token coordinates in registers (zero overhead inside K-loop for dense; <=32 tok for ID).
    // Up to BN tokens across CTA threads: thread tid (< BN) loads its token index.
    __shared__ int tok_act[BN];
    if (tid < BN) {
        if (tid < n_valid) {
            tok_act[tid] = USE_ID ? idmap.pair_act[tile_off + tid] : (n_start + tid);
        } else {
            tok_act[tid] = -1;
        }
    }
    __syncthreads();

    auto issue_stage = [&](int stage, int u) {
        if (slab_valid && (!USE_ID || exp_id >= 0)) {
            s4g64_warp_cp_async_unit(&sm.w[stage][warp], my_slab_ptr + (size_t) u * S4G64_UNIT_BYTES, lane);
        }
        // Cooperative cp.async of BN * 64B = WT * 32 chunks across NW * 32 threads
        constexpr int TOTAL_CHUNKS = BN * 4;
        for (int idx = tid; idx < TOTAL_CHUNKS; idx += NW * 32) {
            const int tok = idx >> 2;
            const int c16 = idx & 3;
            const int act = tok_act[tok];
            const bool pred = (act >= 0);
            const int8_t * src_p = pred ? (x_q + (size_t) act * K + (size_t) u * 64 + c16 * 16) : x_q;
            s4g64_cp_async16(&sm.xq[stage][tok][c16 * 16], src_p, pred);
        }
        if (tid < BN) {
            const int act = tok_act[tid];
            sm.xs[stage][tid] = (act >= 0) ? __ldg(&xs[(size_t) u * xs_stride + act]) : 0.0f;
        }
        s4g64_cp_async_commit();
    };

    float acc[WT][4];
#pragma unroll
    for (int nt = 0; nt < WT; ++nt) {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    }

    if (!USE_ID || exp_id >= 0) {
        int cur = 0;
        issue_stage(0, u_start);

        for (int u = u_start; u < u_end; ++u) {
            if (u + 1 < u_end) {
                issue_stage(cur ^ 1, u + 1);
                s4g64_cp_async_wait<1>();
            } else {
                s4g64_cp_async_wait<0>();
            }
            __syncthreads();

            if (slab_valid) {
                const float s0 = __half2float(__ushort_as_half(sm.w[cur][warp].d[g]));
                const float s1 = __half2float(__ushort_as_half(sm.w[cur][warp].d[g + 8]));

                int c[WT][4];
#pragma unroll
                for (int nt = 0; nt < WT; ++nt) {
                    c[nt][0] = S4G64_I2F_BIAS_I;
                    c[nt][1] = S4G64_I2F_BIAS_I;
                    c[nt][2] = S4G64_I2F_BIAS_I;
                    c[nt][3] = S4G64_I2F_BIAS_I;
                }

                // h = 0 (k = 0..31) and h = 1 (k = 32..63) chained cleanly in int32 registers
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint32_t a[4];
                    s4g64_unpack_s4_to_s8(sm.w[cur][warp].q[2 * h + 0][lane], a[0], a[2]);
                    s4g64_unpack_s4_to_s8(sm.w[cur][warp].q[2 * h + 1][lane], a[1], a[3]);
                    const int k0 = h * 32 + 4 * t;
#pragma unroll
                    for (int nt = 0; nt < WT; ++nt) {
                        uint32_t b[2];
                        b[0] = *reinterpret_cast<const uint32_t *>(&sm.xq[cur][nt * 8 + g][k0]);
                        b[1] = *reinterpret_cast<const uint32_t *>(&sm.xq[cur][nt * 8 + g][k0 + 16]);
                        s4g64_mma_m16n8k32_s8(c[nt], a, b, c[nt]);
                    }
                }

#pragma unroll
                for (int nt = 0; nt < WT; ++nt) {
                    const float sx0 = sm.xs[cur][nt * 8 + 2 * t + 0];
                    const float sx1 = sm.xs[cur][nt * 8 + 2 * t + 1];
                    s4g64_epilogue_magic_c_mma(c[nt], s0, s1, sx0, sx1, acc[nt]);
                }
            }

            cur ^= 1;
            __syncthreads();
        }
    }

    if (!slab_valid) {
        return;
    }

    const int row0 = my_slab * 16 + g;
    const int row1 = row0 + 8;
    float * dst_base = y_out + ((split_k > 1 && !USE_ID) ? (size_t) sk_idx * y_part_stride : 0u);

#pragma unroll
    for (int nt = 0; nt < WT; ++nt) {
        const int tok0 = nt * 8 + 2 * t + 0;
        const int tok1 = nt * 8 + 2 * t + 1;
        const float o0 = (tensor_scale == 1.0f) ? acc[nt][0] : (acc[nt][0] * tensor_scale);
        const float o1 = (tensor_scale == 1.0f) ? acc[nt][1] : (acc[nt][1] * tensor_scale);
        const float o2 = (tensor_scale == 1.0f) ? acc[nt][2] : (acc[nt][2] * tensor_scale);
        const float o3 = (tensor_scale == 1.0f) ? acc[nt][3] : (acc[nt][3] * tensor_scale);

        if constexpr (USE_ID) {
            if (tok0 < n_valid) {
                const int64_t off0 = idmap.pair_y[tile_off + tok0] + ((split_k > 1) ? (int64_t) sk_idx * y_part_stride : 0);
                if (row0 < M) dst_base[off0 + row0] = o0;
                if (row1 < M) dst_base[off0 + row1] = o2;
            }
            if (tok1 < n_valid) {
                const int64_t off1 = idmap.pair_y[tile_off + tok1] + ((split_k > 1) ? (int64_t) sk_idx * y_part_stride : 0);
                if (row0 < M) dst_base[off1 + row0] = o1;
                if (row1 < M) dst_base[off1 + row1] = o3;
            }
        } else {
            if (tok0 < n_valid) {
                const size_t col0 = (size_t) (n_start + tok0) * M;
                if (row0 < M) dst_base[col0 + row0] = o0;
                if (row1 < M) dst_base[col0 + row1] = o2;
            }
            if (tok1 < n_valid) {
                const size_t col1 = (size_t) (n_start + tok1) * M;
                if (row0 < M) dst_base[col1 + row0] = o1;
                if (row1 < M) dst_base[col1 + row1] = o3;
            }
        }
    }
}

// K2 (T = 33..64): BM=64 x BN=64 CTA using 2x2 warps (4 warps/CTA).
// Each warp covers 2 M-slabs (32 rows) x 4 N-8-tiles (32 tokens) while sharing weights in SMEM,
// reading weights ONCE across up to T=64 tokens and keeping integer C registers to [4][4] via m=0..1 loop.
template <bool USE_ID>
__global__ void __launch_bounds__(128, 3)
k_s4g64_w4a8_decode_64x64(
        const void *   __restrict__ w_data,
        const int8_t * __restrict__ x_q,
        const float *  __restrict__ xs,
        float *        __restrict__ y_out,
        int            M,
        int            K,
        int            N,
        int            xs_stride,
        int            split_k,
        int64_t        exp_w_stride_bytes,
        int64_t        y_part_stride,
        S4g64IdMap     idmap,
        float          tensor_scale) {
    constexpr int BN = 64;
    constexpr int X_STRIDE = 80;

    const int n_units   = K >> 6;
    const int n_slabs_m = (M + 15) >> 4;
    const int m_slab_base = blockIdx.x * 4;
    if (m_slab_base >= n_slabs_m) {
        return;
    }

    int sk_idx = 0, tile_n = 0, exp_id = 0, n_start = 0, n_valid = N, tile_off = 0;
    if constexpr (USE_ID) {
        const int n_tiles = idmap.hdr[0];
        tile_n = blockIdx.y;
        if (tile_n >= n_tiles) return;
        sk_idx   = blockIdx.z;
        exp_id   = idmap.tile_exp[tile_n];
        tile_off = idmap.tile_off[tile_n];
        n_valid  = idmap.tile_cnt[tile_n];
    } else {
        const int grid_n = (N + BN - 1) / BN;
        tile_n  = blockIdx.y % grid_n;
        sk_idx  = blockIdx.y / grid_n;
        n_start = tile_n * BN;
        if (n_start >= N) return;
        n_valid = min(BN, N - n_start);
    }

    const int u_per_sk = (n_units + split_k - 1) / split_k;
    const int u_start  = sk_idx * u_per_sk;
    const int u_end    = min(n_units, u_start + u_per_sk);
    if (u_start >= u_end) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1; // 0..1 -> 2 slabs
    const int wn   = warp & 1;  // 0..1 -> 4 n8 tiles
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const uint8_t * exp_base = (const uint8_t *) w_data + ((USE_ID && exp_id >= 0) ? (size_t) exp_id * exp_w_stride_bytes : 0u);
    const size_t    slab_bytes = (size_t) n_units * S4G64_UNIT_BYTES;

    struct __align__(16) Smem64 {
        S4g64SmemUnit w[2][4];
        int8_t        xq[2][BN][X_STRIDE];
        float         xs[2][BN];
    };
    __shared__ Smem64 sm;
    __shared__ int    tok_act[BN];

    if (tid < BN) {
        tok_act[tid] = (tid < n_valid) ? (USE_ID ? idmap.pair_act[tile_off + tid] : (n_start + tid)) : -1;
    }
    __syncthreads();

    auto issue_stage = [&](int stage, int u) {
        // Each of the 4 warps loads 1 of the 4 weight units
        const int s_idx = m_slab_base + warp;
        if (s_idx < n_slabs_m && (!USE_ID || exp_id >= 0)) {
            s4g64_warp_cp_async_unit(&sm.w[stage][warp], exp_base + (size_t) s_idx * slab_bytes + (size_t) u * S4G64_UNIT_BYTES, lane);
        }
        constexpr int TOTAL_CHUNKS = BN * 4; // 256 chunks / 128 threads = 2 per thread
        for (int idx = tid; idx < TOTAL_CHUNKS; idx += 128) {
            const int tok = idx >> 2;
            const int c16 = idx & 3;
            const int act = tok_act[tok];
            const bool pred = (act >= 0);
            const int8_t * src_p = pred ? (x_q + (size_t) act * K + (size_t) u * 64 + c16 * 16) : x_q;
            s4g64_cp_async16(&sm.xq[stage][tok][c16 * 16], src_p, pred);
        }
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
        int cur = 0;
        issue_stage(0, u_start);

        for (int u = u_start; u < u_end; ++u) {
            if (u + 1 < u_end) {
                issue_stage(cur ^ 1, u + 1);
                s4g64_cp_async_wait<1>();
            } else {
                s4g64_cp_async_wait<0>();
            }
            __syncthreads();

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

            cur ^= 1;
            __syncthreads();
        }
    }

    float * dst_base = y_out + ((split_k > 1 && !USE_ID) ? (size_t) sk_idx * y_part_stride : 0u);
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
                    const int64_t off0 = idmap.pair_y[tile_off + tok0] + ((split_k > 1) ? (int64_t) sk_idx * y_part_stride : 0);
                    if (row0 < M) dst_base[off0 + row0] = o0;
                    if (row1 < M) dst_base[off0 + row1] = o2;
                }
                if (tok1 < n_valid) {
                    const int64_t off1 = idmap.pair_y[tile_off + tok1] + ((split_k > 1) ? (int64_t) sk_idx * y_part_stride : 0);
                    if (row0 < M) dst_base[off1 + row0] = o1;
                    if (row1 < M) dst_base[off1 + row1] = o3;
                }
            } else {
                if (tok0 < n_valid) {
                    const size_t col0 = (size_t) (n_start + tok0) * M;
                    if (row0 < M) dst_base[col0 + row0] = o0;
                    if (row1 < M) dst_base[col0 + row1] = o2;
                }
                if (tok1 < n_valid) {
                    const size_t col1 = (size_t) (n_start + tok1) * M;
                    if (row0 < M) dst_base[col1 + row0] = o1;
                    if (row1 < M) dst_base[col1 + row1] = o3;
                }
            }
        }
    }
}

// W4A16 Fallback (HMMA.16816.F32.F16.F16.F32) consuming exact 544 B S4G64 units via 0x6400 unpack + shuffle.
template <int WT>
__global__ void __launch_bounds__(128, 4)
k_s4g64_w4a16_dense(
        const void *   __restrict__ w_data,
        const __half * __restrict__ x_f16,
        const float *  __restrict__ xs,
        float *        __restrict__ y_out,
        int            M,
        int            K,
        int            N,
        int            xs_stride,
        float          tensor_scale) {
    static_assert(WT >= 1 && WT <= 4, "WT must be 1..4");
    constexpr int NW = 4;
    constexpr int BN = WT * 8;
    constexpr int XF16_STRIDE = 72; // 144 B/tok = 9x16B, 36 banks -> 0 bank conflicts on half2 LDS.32

    const int n_units   = K >> 6;
    const int n_slabs_m = (M + 15) >> 4;
    const int m_slab_base = blockIdx.x * NW;
    const int tile_n = blockIdx.y;
    const int n_start = tile_n * BN;
    if (m_slab_base >= n_slabs_m || n_start >= N) return;
    const int n_valid = min(BN, N - n_start);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int       my_slab    = m_slab_base + warp;
    const bool      slab_valid = (my_slab < n_slabs_m);
    const size_t    slab_bytes = (size_t) n_units * S4G64_UNIT_BYTES;
    const uint8_t * my_slab_ptr = (const uint8_t *) w_data + (size_t) min(my_slab, n_slabs_m - 1) * slab_bytes;

    struct __align__(16) SmemA16 {
        S4g64SmemUnit w[2][NW];
        __half        x[2][BN][XF16_STRIDE];
        float         xs[2][BN];
    };
    __shared__ SmemA16 sm;

    auto issue_stage = [&](int stage, int u) {
        if (slab_valid) {
            s4g64_warp_cp_async_unit(&sm.w[stage][warp], my_slab_ptr + (size_t) u * S4G64_UNIT_BYTES, lane);
        }
        // Each token has 64 halves = 128 B = 8 x 16 B chunks
        constexpr int TOTAL_CHUNKS = BN * 8;
        for (int idx = tid; idx < TOTAL_CHUNKS; idx += NW * 32) {
            const int tok = idx >> 3;
            const int c16 = idx & 7;
            const bool pred = (tok < n_valid);
            const __half * src_p = pred ? (x_f16 + (size_t) (n_start + tok) * K + (size_t) u * 64 + c16 * 8) : x_f16;
            s4g64_cp_async16(&sm.x[stage][tok][c16 * 8], src_p, pred);
        }
        if (tid < BN) {
            sm.xs[stage][tid] = (tid < n_valid) ? __ldg(&xs[(size_t) u * xs_stride + (n_start + tid)]) : 0.0f;
        }
        s4g64_cp_async_commit();
    };

    float acc[WT][4];
#pragma unroll
    for (int nt = 0; nt < WT; ++nt) {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    }

    int cur = 0;
    issue_stage(0, 0);

    for (int u = 0; u < n_units; ++u) {
        if (u + 1 < n_units) {
            issue_stage(cur ^ 1, u + 1);
            s4g64_cp_async_wait<1>();
        } else {
            s4g64_cp_async_wait<0>();
        }
        __syncthreads();

        if (slab_valid) {
            const float s0 = __half2float(__ushort_as_half(sm.w[cur][warp].d[g]));
            const float s1 = __half2float(__ushort_as_half(sm.w[cur][warp].d[g + 8]));

            float cf[WT][4];
#pragma unroll
            for (int nt = 0; nt < WT; ++nt) {
                cf[nt][0] = cf[nt][1] = cf[nt][2] = cf[nt][3] = 0.0f;
            }

#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t le01, le23, lo01, lo23;
                uint32_t he01, he23, ho01, ho23;
                s4g64_unpack_s4_to_f16_q(sm.w[cur][warp].q[2 * h + 0][lane], le01, le23, lo01, lo23);
                s4g64_unpack_s4_to_f16_q(sm.w[cur][warp].q[2 * h + 1][lane], he01, he23, ho01, ho23);

                // k = [h*32 + 0 .. 15]
                {
                    uint32_t a[4];
                    s4g64_f16_quad_to_hmma(le01, le23, he01, he23, lane, a[0], a[1], a[2], a[3]);
                    const int k0 = h * 32 + 2 * t;
#pragma unroll
                    for (int nt = 0; nt < WT; ++nt) {
                        uint32_t b[2];
                        b[0] = *reinterpret_cast<const uint32_t *>(&sm.x[cur][nt * 8 + g][k0]);
                        b[1] = *reinterpret_cast<const uint32_t *>(&sm.x[cur][nt * 8 + g][k0 + 8]);
                        s4g64_mma_m16n8k16_f16(cf[nt], a, b, cf[nt]);
                    }
                }
                // k = [h*32 + 16 .. 31]
                {
                    uint32_t a[4];
                    s4g64_f16_quad_to_hmma(lo01, lo23, ho01, ho23, lane, a[0], a[1], a[2], a[3]);
                    const int k0 = h * 32 + 16 + 2 * t;
#pragma unroll
                    for (int nt = 0; nt < WT; ++nt) {
                        uint32_t b[2];
                        b[0] = *reinterpret_cast<const uint32_t *>(&sm.x[cur][nt * 8 + g][k0]);
                        b[1] = *reinterpret_cast<const uint32_t *>(&sm.x[cur][nt * 8 + g][k0 + 8]);
                        s4g64_mma_m16n8k16_f16(cf[nt], a, b, cf[nt]);
                    }
                }
            }

#pragma unroll
            for (int nt = 0; nt < WT; ++nt) {
                const float sx0 = sm.xs[cur][nt * 8 + 2 * t + 0];
                const float sx1 = sm.xs[cur][nt * 8 + 2 * t + 1];
                acc[nt][0] = fmaf(cf[nt][0], s0 * sx0, acc[nt][0]);
                acc[nt][1] = fmaf(cf[nt][1], s0 * sx1, acc[nt][1]);
                acc[nt][2] = fmaf(cf[nt][2], s1 * sx0, acc[nt][2]);
                acc[nt][3] = fmaf(cf[nt][3], s1 * sx1, acc[nt][3]);
            }
        }

        cur ^= 1;
        __syncthreads();
    }

    if (!slab_valid) return;
    const int row0 = my_slab * 16 + g;
    const int row1 = row0 + 8;
#pragma unroll
    for (int nt = 0; nt < WT; ++nt) {
        const int tok0 = nt * 8 + 2 * t + 0;
        const int tok1 = nt * 8 + 2 * t + 1;
        if (tok0 < n_valid) {
            const size_t col0 = (size_t) (n_start + tok0) * M;
            if (row0 < M) y_out[col0 + row0] = (tensor_scale == 1.0f) ? acc[nt][0] : (acc[nt][0] * tensor_scale);
            if (row1 < M) y_out[col0 + row1] = (tensor_scale == 1.0f) ? acc[nt][2] : (acc[nt][2] * tensor_scale);
        }
        if (tok1 < n_valid) {
            const size_t col1 = (size_t) (n_start + tok1) * M;
            if (row0 < M) y_out[col1 + row0] = (tensor_scale == 1.0f) ? acc[nt][1] : (acc[nt][1] * tensor_scale);
            if (row1 < M) y_out[col1 + row1] = (tensor_scale == 1.0f) ? acc[nt][3] : (acc[nt][3] * tensor_scale);
        }
    }
}

// Native W4A4 (IMMA.16864.S4) reference/test kernel consuming canonical 544 B S4G64 units directly.
// Used by G2 cross-path A8(|q|<=7) == A4 bit-exact proof (and as building block if A4 prefill clears G1).
template <int WT>
__global__ void __launch_bounds__(128, 4)
k_s4g64_w4a4_ref(
        const void *     __restrict__ w_data,
        const uint32_t * __restrict__ x_s4,
        const float *    __restrict__ xs,
        float *          __restrict__ y_out,
        int              M,
        int              K,
        int              N,
        int              xs_stride,
        float            tensor_scale) {
    static_assert(WT >= 1 && WT <= 4, "WT must be 1..4");
    constexpr int NW = 4;
    constexpr int BN = WT * 8;
    constexpr int XS4_STRIDE = 12; // 12 uint32_t/tok = 48 B -> 16B aligned for cp.async & 0 bank conflicts on LDS

    const int n_units   = K >> 6;
    const int n_slabs_m = (M + 15) >> 4;
    const int m_slab_base = blockIdx.x * NW;
    const int tile_n = blockIdx.y;
    const int n_start = tile_n * BN;
    if (m_slab_base >= n_slabs_m || n_start >= N) return;
    const int n_valid = min(BN, N - n_start);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int       my_slab    = m_slab_base + warp;
    const bool      slab_valid = (my_slab < n_slabs_m);
    const size_t    slab_bytes = (size_t) n_units * S4G64_UNIT_BYTES;
    const uint8_t * my_slab_ptr = (const uint8_t *) w_data + (size_t) min(my_slab, n_slabs_m - 1) * slab_bytes;

    struct __align__(16) SmemA4 {
        S4g64SmemUnit w[2][NW];
        uint32_t      x[2][BN][XS4_STRIDE];
        float         xs[2][BN];
    };
    __shared__ SmemA4 sm;

    auto issue_stage = [&](int stage, int u) {
        if (slab_valid) {
            s4g64_warp_cp_async_unit(&sm.w[stage][warp], my_slab_ptr + (size_t) u * S4G64_UNIT_BYTES, lane);
        }
        // 8 uint32_t per token = 32 B = 2 x 16 B chunks
        constexpr int TOTAL_CHUNKS = BN * 2;
        for (int idx = tid; idx < TOTAL_CHUNKS; idx += NW * 32) {
            const int tok = idx >> 1;
            const int c16 = idx & 1;
            const bool pred = (tok < n_valid);
            const uint32_t * src_p = pred ? (x_s4 + (size_t) (n_start + tok) * (K >> 3) + (size_t) u * 8 + c16 * 4) : x_s4;
            s4g64_cp_async16(&sm.x[stage][tok][c16 * 4], src_p, pred);
        }
        if (tid < BN) {
            sm.xs[stage][tid] = (tid < n_valid) ? __ldg(&xs[(size_t) u * xs_stride + (n_start + tid)]) : 0.0f;
        }
        s4g64_cp_async_commit();
    };

    float acc[WT][4];
#pragma unroll
    for (int nt = 0; nt < WT; ++nt) {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    }

    int cur = 0;
    issue_stage(0, 0);

    for (int u = 0; u < n_units; ++u) {
        if (u + 1 < n_units) {
            issue_stage(cur ^ 1, u + 1);
            s4g64_cp_async_wait<1>();
        } else {
            s4g64_cp_async_wait<0>();
        }
        __syncthreads();

        if (slab_valid) {
            const float s0 = __half2float(__ushort_as_half(sm.w[cur][warp].d[g]));
            const float s1 = __half2float(__ushort_as_half(sm.w[cur][warp].d[g + 8]));

            uint32_t a[4];
            a[0] = sm.w[cur][warp].q[0][lane];
            a[1] = sm.w[cur][warp].q[1][lane];
            a[2] = sm.w[cur][warp].q[2][lane];
            a[3] = sm.w[cur][warp].q[3][lane];

#pragma unroll
            for (int nt = 0; nt < WT; ++nt) {
                int c[4] = { S4G64_I2F_BIAS_I, S4G64_I2F_BIAS_I, S4G64_I2F_BIAS_I, S4G64_I2F_BIAS_I };
                uint32_t b[2];
                b[0] = sm.x[cur][nt * 8 + g][t];
                b[1] = sm.x[cur][nt * 8 + g][4 + t];
                s4g64_mma_m16n8k64_s4(c, a, b, c);
                const float sx0 = sm.xs[cur][nt * 8 + 2 * t + 0];
                const float sx1 = sm.xs[cur][nt * 8 + 2 * t + 1];
                s4g64_epilogue_magic_c_mma(c, s0, s1, sx0, sx1, acc[nt]);
            }
        }

        cur ^= 1;
        __syncthreads();
    }

    if (!slab_valid) return;
    const int row0 = my_slab * 16 + g;
    const int row1 = row0 + 8;
#pragma unroll
    for (int nt = 0; nt < WT; ++nt) {
        const int tok0 = nt * 8 + 2 * t + 0;
        const int tok1 = nt * 8 + 2 * t + 1;
        if (tok0 < n_valid) {
            const size_t col0 = (size_t) (n_start + tok0) * M;
            if (row0 < M) y_out[col0 + row0] = (tensor_scale == 1.0f) ? acc[nt][0] : (acc[nt][0] * tensor_scale);
            if (row1 < M) y_out[col0 + row1] = (tensor_scale == 1.0f) ? acc[nt][2] : (acc[nt][2] * tensor_scale);
        }
        if (tok1 < n_valid) {
            const size_t col1 = (size_t) (n_start + tok1) * M;
            if (row0 < M) y_out[col1 + row0] = (tensor_scale == 1.0f) ? acc[nt][1] : (acc[nt][1] * tensor_scale);
            if (row1 < M) y_out[col1 + row1] = (tensor_scale == 1.0f) ? acc[nt][3] : (acc[nt][3] * tensor_scale);
        }
    }
}

// Deterministic Split-K vector reduction over split_k partial buffers.
static __global__ void k_s4g64_splitk_reduce(
        const float * __restrict__ y_part,
        float *       __restrict__ y_out,
        size_t        total_f4,
        int           split_k) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_f4) return;
    const float4 * src4 = (const float4 *) y_part;
    float4 acc = src4[idx];
    for (int s = 1; s < split_k; ++s) {
        const float4 v = src4[(size_t) s * total_f4 + idx];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    ((float4 *) y_out)[idx] = acc;
}
