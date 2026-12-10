#pragma once
// [P35-HCDV1] Verify-width (T = 2..8) IMMA2 hyper-connection down stage 1 with 4-warp CTAs.
// Included by hc-q8-dp4a.cu after namespace hctc (uses its file-static helpers and counters).
//
// k_hc_down_imma2_s1 runs one 8-warp CTA per (slab, split): 17 x 8 = 136 CTAs at <= 3 per SM, one load-then-compute round
// each. This variant splits every CTA in two along the warp pairs (grid z = 2): 272 CTAs of 4 warps, same tiles, same
// per-warp math. On 82-84 SMs the busiest SM still holds 16 warps (4 x 4 instead of 2 x 8), and the finisher reads 5x the
// partials with twice the arrivals. MEASURED-NEGATIVE (PROF35 B11, RTX 3090 300 W): +2% per call at T=2 to +96% at T=8.
//
// Bit-identical to k_hc_down_imma2_s1 by construction. The base sums the eight warp accumulators of one split as
// ((((((w0 + w1) + w2) + w3) + w4) + w5) + w6) + w7 and the finisher adds the splits 0..split_k-1 onto 0.0f. Here the
// z = 0 CTA writes the prefix P0 = ((w0 + w1) + w2) + w3, the z = 1 CTA writes w4..w7 separately, and the finisher forms
// (((P0 + w4) + w5) + w6) + w7 per split before adding the splits in the same order. part holds
// HCDV1_PARTS * split_k * n_rows * T floats (5x the base).
// GGML_CUDA_P35_HCD_V1=1 turns it on in the launcher (default off).

namespace hctc {

static constexpr int HCDV1_PARTS = 5;   // P0 + w4..w7

static __global__ void __launch_bounds__(128, 6)
k_hc_down_imma2_s1w4(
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
    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ int last_s;
    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;          // 0..3 inside this CTA
    const int lane  = tid & 31;
    const int zh    = (int) blockIdx.z;  // 0: base warps 0..3, 1: base warps 4..7
    const int lpair = warp >> 1;
    const int pair  = zh * 2 + lpair;    // base pair index 0..3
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

    const int64_t plane = (int64_t) n_rows * T;
    float * const pbase = part + (int64_t) sp * HCDV1_PARTS * plane;
    const int r0 = row0 + g;
    const int r1 = r0 + 8;
    const int c0 = 2 * t;
    const int c1 = c0 + 1;

    if (zh == 0) {
        float * const red = reinterpret_cast<float *>(smem);
        if (warp > 0) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                red[((warp - 1) * 4 + k) * 32 + lane] = acc[k];
            }
        }
        __syncthreads();
        if (warp == 0) {
#pragma unroll
            for (int w = 0; w < 3; ++w) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    acc[k] += red[(w * 4 + k) * 32 + lane];
                }
            }
        }
    }
    // z = 0: warp 0 writes P0 into plane 0; z = 1: warp w writes its own accumulator into plane 1 + w (= base warp 4 + w)
    if (zh == 1 || warp == 0) {
        float * const p = pbase + (zh == 0 ? 0 : (int64_t) (1 + warp) * plane);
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

    __threadfence();
    __syncthreads();
    const bool fuse_act = (act_slot >= 0 && R == 256 && slab < 16);
    if (tid == 0) {
        const int slot_idx = fuse_act ? (slab >> 1) : (act_slot >= 0 && R == 256 ? (8 + (slab - 16)) : slab);
        // two CTAs per (slab, split) now: 2 x split_k arrivals per slab, 4 x split_k per fused 32-row pair
        const unsigned int target = fuse_act ? (unsigned int) (4 * split_k - 1) : (unsigned int) (2 * split_k - 1);
        const unsigned int prev = atomicAdd(&g_down_arrive[cnt_off + slot_idx], 1u);
        const bool is_last = (prev == target);
        last_s = is_last ? 1 : 0;
        if (is_last) {
            g_down_arrive[cnt_off + slot_idx] = 0u;
        }
    }
    __syncthreads();
    if (!last_s) {
        return;
    }
    __threadfence();

    // base order: per split s, (((P0 + w4) + w5) + w6) + w7, then v = 0 + split 0 + split 1 + ...
    auto sum_parts = [&](int k, int tk) -> float {
        float v = 0.0f;
        for (int s_idx = 0; s_idx < split_k; ++s_idx) {
            const float * ps = part + (int64_t) s_idx * HCDV1_PARTS * plane + (int64_t) k * T + tk;
            float p = __ldcg(ps);
            p += __ldcg(ps + plane);
            p += __ldcg(ps + 2 * plane);
            p += __ldcg(ps + 3 * plane);
            p += __ldcg(ps + 4 * plane);
            v += p;
        }
        return v;
    };

    if (fuse_act) {
        const int p32 = slab >> 1;
        const int k   = p32 * 32 + lane;
        uint2 * const axq = g_act_xq + (int64_t) act_slot * (8 * 8 * 8);
        float * const axs = g_act_xs + (int64_t) act_slot * (8 * 8);
        for (int tk = warp; tk < T; tk += 4) {   // base: one warp per token (8 warps); here 4 warps loop
            const float v    = sum_parts(k, tk);
            const float a    = lo_scale * v;
            const float silu = a / (1.0f + expf(-a));
            dst[tk * R + k]  = silu;
            quant32_imma2_warp(silu, lane, axq + (p32 * 8 + tk) * 8, axs + p32 * 8 + tk);
        }
    } else {
        // 128 threads = the base's tid < 16 * 8 finisher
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
#else
    GGML_UNUSED_VARS(wd, sd, wi, si, Xq, Xs, part, R, n_rows, hc_dim, T, split_k, cnt_off, act_slot, lo_scale, inj_scale, dst);
#endif
}

} // namespace hctc
