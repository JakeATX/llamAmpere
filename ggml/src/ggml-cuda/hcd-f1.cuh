#pragma once
// [P35-HCDF1] Verify-width (T = 2..8) IMMA2 hyper-connection down stage 1 with a cheaper finish.
// Included by hc-q8-dp4a.cu after namespace hctc (uses its file-static helpers and counters).
//
// The base k_hc_down_imma2_s1 ends every CTA with __threadfence() in all 256 threads, an atomicAdd on the slab counter, and
// a second __threadfence() in the last CTA before it reads the split partials. Bench B11b: that finish is 1.4-2.1 us of a
// 9-10 us call. Variants (GGML_CUDA_P35_HCD_F1, default off):
//   =1  NW = 8 (base geometry and math), the handshake is __syncthreads() + one acq_rel atomicAdd from thread 0 (release
//       publishes the CTA's partial writes, acquire in the last CTA makes every split visible after the next barrier).
//       Same float operations in the same order: bit-identical to the base.
//   =2  NW = 4 (P35-HCDV1 geometry, 272 CTAs of 4 warps, body 3-4% faster in B11b), and the second CTA of a split sums its
//       own warps ((w4 + w5) + w6) + w7 = Q, so the finisher reads 2 planes per split (P0 + Q) instead of 5. Rounding-only:
//       the base adds w4..w7 onto P0 one by one; here P0 + Q. Needs the KLD < 0.0001 check before any default.
//       Uses the acq_rel handshake too.

namespace hctc {

template <int NW>
struct hcd_f1_cfg {
    static constexpr int PARTS = NW == 8 ? 1 : 2;
};

static __device__ __forceinline__ unsigned int hcd_f1_atom_add_acq_rel(unsigned int * p, unsigned int v) {
    unsigned int old;
    asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
}

template <int NW>
static __global__ void __launch_bounds__(NW * 32, NW == 8 ? 3 : 6)
k_hc_down_imma2_f1(
        const char  * __restrict__ wd, const int64_t sd,
        const char  * __restrict__ wi, const int64_t si,
        const uint2 * __restrict__ Xq,
        const float * __restrict__ Xs,
        float       * __restrict__ part,
        const int R, const int n_rows, const int hc_dim,
        const int T, const int split_k,
        const int cnt_off, const int act_slot,
        const float lo_scale, const float inj_scale,
        float       * __restrict__ dst) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int PARTS = hcd_f1_cfg<NW>::PARTS;
    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ int last_s;
    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int zh    = NW == 8 ? 0 : (int) blockIdx.z;
    const int lpair = warp >> 1;
    const int pair  = zh * (NW / 2) + lpair;
    const int half  = warp & 1;
    const int p_tid = (half << 5) | lane;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int slab  = (int) blockIdx.x;
    const int sp    = (int) blockIdx.y;

    const int n_tiles_tot  = hc_dim >> 8;
    const int tiles_per_sp = n_tiles_tot / split_k;
    const int tile_beg     = sp * tiles_per_sp;
    const int tile_end     = tile_beg + tiles_per_sp;

    uint8_t * const pair_s = smem + lpair * WARP_TILE_B;
    const uint64_t  pol    = l2_evict_first();
    const int       row0   = slab * 16;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (int tile_base = tile_beg; tile_base < tile_end; tile_base += 4) {
        const int tile = tile_base + pair;
        if (tile < tile_end) {
            const int64_t byte_off = (int64_t) tile * TILE_ROW_BYTES;
#pragma unroll
            for (int it = 0; it < 5; ++it) {
                const int idx = it * 64 + p_tid;
                if (idx < 272) {
                    const int r   = idx / 17;
                    const int c16 = idx - r * 17;
                    const int k   = row0 + r;
                    uint8_t * dst_p = pair_s + r * TILE_ROW_BYTES + c16 * 16;
                    if (k < n_rows) {
                        const char * row_p = (k < R) ? (wd + (int64_t) k * sd) : (wi + (int64_t) (k - R) * si);
                        cp_async16_ef(dst_p, row_p + byte_off + c16 * 16, pol);
                    } else {
                        *reinterpret_cast<uint4 *>(dst_p) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        if (tile < tile_end) {
            eval_half4_imma2(pair_s, Xq, Xs, tile * 8 + half * 4, half * 2, T, g, t, acc);
        }
        __syncthreads();
    }

    // warp 0 sums the CTA's warps in order (base: w0 + w1 + ... + w7; NW = 4: w0..w3 or w4..w7)
    float * const red = reinterpret_cast<float *>(smem);
    if (warp > 0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            red[((warp - 1) * 4 + k) * 32 + lane] = acc[k];
        }
    }
    __syncthreads();

    const int64_t plane = (int64_t) n_rows * T;
    if (warp == 0) {
#pragma unroll
        for (int w = 0; w < NW - 1; ++w) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc[k] += red[(w * 4 + k) * 32 + lane];
            }
        }
        float * const p = part + ((int64_t) sp * PARTS + zh) * plane;
        const int r0 = row0 + g;
        const int r1 = r0 + 8;
        const int c0 = 2 * t;
        const int c1 = c0 + 1;
        if (c0 < T) {
            if (r0 < n_rows) p[(int64_t) r0 * T + c0] = acc[0];
            if (r1 < n_rows) p[(int64_t) r1 * T + c0] = acc[2];
        }
        if (c1 < T) {
            if (r0 < n_rows) p[(int64_t) r0 * T + c1] = acc[1];
            if (r1 < n_rows) p[(int64_t) r1 * T + c1] = acc[3];
        }
    }

    if (cnt_off < 0) {
        return;
    }

    __syncthreads();   // warp 0's partial stores happen-before thread 0's release below
    const bool fuse_act = (act_slot >= 0 && R == 256 && slab < 16);
    if (tid == 0) {
        const int slot_idx = fuse_act ? (slab >> 1) : (act_slot >= 0 && R == 256 ? (8 + (slab - 16)) : slab);
        const unsigned int per = (unsigned int) (PARTS * split_k);
        const unsigned int target = fuse_act ? 2u * per - 1u : per - 1u;
        const unsigned int prev = hcd_f1_atom_add_acq_rel(&g_down_arrive[cnt_off + slot_idx], 1u);
        const bool is_last = (prev == target);
        last_s = is_last ? 1 : 0;
        if (is_last) {
            g_down_arrive[cnt_off + slot_idx] = 0u;
        }
    }
    __syncthreads();   // thread 0's acquire happens-before every thread's partial reads below
    if (!last_s) {
        return;
    }

    auto sum_parts = [&](int k, int tk) -> float {
        float v = 0.0f;
        for (int s_idx = 0; s_idx < split_k; ++s_idx) {
            const float * ps = part + (int64_t) s_idx * PARTS * plane + (int64_t) k * T + tk;
            if constexpr (PARTS == 1) {
                v += __ldcg(ps);
            } else {
                v += __ldcg(ps) + __ldcg(ps + plane);
            }
        }
        return v;
    };

    if (fuse_act) {
        const int p32 = slab >> 1;
        const int k   = p32 * 32 + lane;
        uint2 * const axq = g_act_xq + (int64_t) act_slot * (8 * 8 * 8);
        float * const axs = g_act_xs + (int64_t) act_slot * (8 * 8);
        for (int tk = warp; tk < T; tk += NW) {
            const float v    = sum_parts(k, tk);
            const float a    = lo_scale * v;
            const float silu = a / (1.0f + expf(-a));
            dst[tk * R + k]  = silu;
            quant32_imma2_warp(silu, lane, axq + (p32 * 8 + tk) * 8, axs + p32 * 8 + tk);
        }
    } else {
        if (tid < 16 * 8) {
            const int k  = row0 + (tid >> 3);
            const int tk = tid & 7;
            if (k < n_rows && tk < T) {
                const float v = sum_parts(k, tk);
                if (k < R) {
                    const float a = lo_scale * v;
                    dst[tk * R + k] = a / (1.0f + expf(-a));
                } else {
                    dst[R * T + tk * (n_rows - R) + (k - R)] = 2.0f / (1.0f + expf(-inj_scale * v));
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(wd, sd, wi, si, Xq, Xs, part, R, n_rows, hc_dim, T, split_k, cnt_off, act_slot, lo_scale, inj_scale, dst);
#endif
}

} // namespace hctc
