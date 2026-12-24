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

// Device helper (large n_routes > 256, or general fallback): bucket MoE routes into expert tiles
// of width BN with zero host sync, using a 32-wide warp-parallel prefix scan over n_exp + 1 buckets
// (eliminates single-thread tid==0 serial scan over ONEGRAPH 3,073-slot banks / 3,074 buckets).
// Dynamic SMEM required: 2 * (n_exp + 1) * sizeof(int).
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
    // sm layout: cnt[n_exp + 1] (index n_exp = invalid/out-of-range routes), off[n_exp + 1]
    extern __shared__ int sm[];
    const int n_buckets = n_exp + 1;
    int * cnt = sm;
    int * off = sm + n_buckets;

    const int tid = threadIdx.x;
    for (int e = tid; e < n_buckets; e += blockDim.x) {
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

    // 32-wide warp-parallel prefix scan over n_buckets = n_exp + 1
    if (tid < 32) {
        int run_off    = 0;
        int run_tiles  = 0;
        int run_active = 0;
        for (int base = 0; base < n_buckets; base += 32) {
            const int e  = base + tid;
            const int ce = (e < n_buckets) ? cnt[e] : 0;
            const int tc = (ce > 0) ? ((ce + bn - 1) / bn) : 0;
            const int ac = (ce > 0 && e < n_exp) ? 1 : 0;

            int inc_c = ce;
            int inc_t = tc;
            int inc_a = ac;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int pc = __shfl_up_sync(0xffffffffu, inc_c, o);
                const int pt = __shfl_up_sync(0xffffffffu, inc_t, o);
                const int pa = __shfl_up_sync(0xffffffffu, inc_a, o);
                if (tid >= o) {
                    inc_c += pc;
                    inc_t += pt;
                    inc_a += pa;
                }
            }
            if (e < n_buckets) {
                const int exc_c = run_off   + inc_c - ce;
                const int exc_t = run_tiles + inc_t - tc;
                off[e] = exc_c;
                if (ce > 0) {
                    const int exp_tag = (e < n_exp) ? e : -1;
                    int tpos = exc_t;
                    for (int bo = 0; bo < ce; bo += bn) {
                        idmap.tile_exp[tpos] = exp_tag;
                        idmap.tile_off[tpos] = exc_c + bo;
                        idmap.tile_cnt[tpos] = min(bn, ce - bo);
                        ++tpos;
                    }
                }
            }
            run_off    += __shfl_sync(0xffffffffu, inc_c, 31);
            run_tiles  += __shfl_sync(0xffffffffu, inc_t, 31);
            run_active += __shfl_sync(0xffffffffu, inc_a, 31);
        }
        if (tid == 0) {
            idmap.hdr[0] = run_tiles;
            idmap.hdr[1] = run_active;
        }
    }
    __syncthreads();

    if (n_routes <= 256) {
        if (tid == 0) {
            for (int r = 0; r < n_routes; ++r) {
                const int ii = r % n_ids;
                const int it = r / n_ids;
                const int e  = *(const int *) (ids_data + (size_t) ii * ids_nb0 + (size_t) it * ids_nb1);
                const int bucket = (e >= 0 && e < n_exp) ? e : n_exp;
                const int pos = off[bucket]++;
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
            const int pos = atomicAdd(&off[bucket], 1);
            const int i11 = ii % ne11;
            idmap.pair_act[pos] = (e >= 0 && e < n_exp) ? (it * ne11 + i11) : -1;
            idmap.pair_y[pos]   = (int64_t) ii * y_nb1_f32 + (int64_t) it * y_nb2_f32;
        }
    }
}

// Fast O(1)-in-n_exp MoE route bucketizer for small route counts (1 <= n_routes <= 256).
// Precondition: blockDim.x == 256, 0 <= n_routes <= 256.
// Uses a 256-thread bitonic sort + 2-level warp scan in 3.1 KB static SMEM (zero n_exp scan,
// independent of ONEGRAPH 3,073-slot cache bank size, deterministic ascending route order).
static __global__ void k_s4g64_ids_helper_small(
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
    __shared__ uint64_t s_kv[256];
    __shared__ int      s_end[256];
    __shared__ int      s_warp[8];
    __shared__ int      s_warp_t[8];
    __shared__ int      s_warp_a[8];

    const int tid      = threadIdx.x; // 0..255
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int n_routes = n_ids * n_tok;
    if (n_routes <= 0) {
        if (tid == 0) {
            idmap.hdr[0] = 0;
            idmap.hdr[1] = 0;
        }
        return;
    }

    if (tid < n_routes) {
        const int ii = tid % n_ids;
        const int it = tid / n_ids;
        const int e  = *(const int *) (ids_data + (size_t) ii * ids_nb0 + (size_t) it * ids_nb1);
        const uint32_t key = (e >= 0 && e < n_exp) ? (uint32_t) e : (uint32_t) n_exp;
        s_kv[tid] = ((uint64_t) key << 32) | (uint32_t) tid;
    } else {
        s_kv[tid] = UINT64_MAX;
    }
    __syncthreads();

    // 256-element parallel bitonic sort ascending on (key << 32) | r
    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const uint64_t a   = s_kv[tid];
                const uint64_t b   = s_kv[ixj];
                const bool     asc = ((tid & k) == 0);
                if ((asc && a > b) || (!asc && a < b)) {
                    s_kv[tid] = b;
                    s_kv[ixj] = a;
                }
            }
            __syncthreads();
        }
    }

    const uint64_t my_kv  = s_kv[tid];
    const uint32_t my_key = (uint32_t) (my_kv >> 32);
    const int      my_r   = (int) (my_kv & 0xFFFFFFFFu);

    bool is_start = false;
    bool is_end   = false;
    if (tid < n_routes) {
        const uint32_t prev_key = (tid > 0) ? (uint32_t) (s_kv[tid - 1] >> 32) : 0xFFFFFFFFu;
        const uint32_t next_key = (tid + 1 < n_routes) ? (uint32_t) (s_kv[tid + 1] >> 32) : 0xFFFFFFFFu;
        is_start = (tid == 0) || (my_key != prev_key);
        is_end   = (tid + 1 == n_routes) || (my_key != next_key);
    }

    // 2-level inclusive max-scan for exact run start index seg
    int seg = (tid < n_routes && is_start) ? tid : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int p = __shfl_up_sync(0xffffffffu, seg, o);
        if (lane >= o) seg = max(seg, p);
    }
    if (lane == 31) s_warp[warp] = seg;
    __syncthreads();
    if (warp == 0) {
        int wv = (lane < 8) ? s_warp[lane] : 0;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const int p = __shfl_up_sync(0xffffffffu, wv, o);
            if (lane >= o) wv = max(wv, p);
        }
        if (lane < 8) s_warp[lane] = wv;
    }
    __syncthreads();
    if (warp > 0) seg = max(seg, s_warp[warp - 1]);

    if (tid < n_routes && is_end) {
        s_end[seg] = tid + 1;
    }
    __syncthreads();

    int tflag   = 0;
    int aflag   = 0;
    int run_end = 0;
    if (tid < n_routes) {
        run_end = s_end[seg];
        const int pos_in_run = tid - seg;
        tflag = ((pos_in_run % bn) == 0) ? 1 : 0;
        aflag = (is_start && (int) my_key < n_exp) ? 1 : 0;
    }

    // 2-level inclusive prefix sum for tile index and active valid expert count
    int tsum = tflag;
    int asum = aflag;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int pt = __shfl_up_sync(0xffffffffu, tsum, o);
        const int pa = __shfl_up_sync(0xffffffffu, asum, o);
        if (lane >= o) {
            tsum += pt;
            asum += pa;
        }
    }
    if (lane == 31) {
        s_warp_t[warp] = tsum;
        s_warp_a[warp] = asum;
    }
    __syncthreads();
    if (warp == 0) {
        int wt = (lane < 8) ? s_warp_t[lane] : 0;
        int wa = (lane < 8) ? s_warp_a[lane] : 0;
#pragma unroll
        for (int o = 1; o < 8; o <<= 1) {
            const int pt = __shfl_up_sync(0xffffffffu, wt, o);
            const int pa = __shfl_up_sync(0xffffffffu, wa, o);
            if (lane >= o) {
                wt += pt;
                wa += pa;
            }
        }
        if (lane < 8) {
            s_warp_t[lane] = wt;
            s_warp_a[lane] = wa;
        }
    }
    __syncthreads();
    if (warp > 0) {
        tsum += s_warp_t[warp - 1];
        asum += s_warp_a[warp - 1];
    }

    if (tid < n_routes) {
        if (tflag) {
            const int tile_idx = tsum - 1;
            idmap.tile_exp[tile_idx] = ((int) my_key < n_exp) ? (int) my_key : -1;
            idmap.tile_off[tile_idx] = tid;
            idmap.tile_cnt[tile_idx] = min(bn, run_end - tid);
        }
        const int ii  = my_r % n_ids;
        const int it  = my_r / n_ids;
        const int i11 = ii % ne11;
        idmap.pair_act[tid] = ((int) my_key < n_exp) ? (it * ne11 + i11) : -1;
        idmap.pair_y[tid]   = (int64_t) ii * y_nb1_f32 + (int64_t) it * y_nb2_f32;
        if (tid == n_routes - 1) {
            idmap.hdr[0] = tsum;
            idmap.hdr[1] = asum;
        }
    }
}

// =================================================================================================
// Direct dp4a GEMV Kernels for T=1..4 (Dense & MoE):
//   - Eliminates 87.5%/75%/62.5%/50% wasted IMMA BN=8 lanes at T=1..4
//   - Zero BAR.SYNC inside K-loop; NW (4 or 8) warps split K in-CTA (high occupancy on small-M down)
//   - 16B-aligned coalesced 512B/warp loads with L2::evict_first + .L2::256B streaming hints
//   - Single-launch T=1 variant fuses inline D*H64 + A8 into dynamic SMEM and skips ids_helper
// =================================================================================================

// Single-launch T=1 direct dp4a GEMV with inline D*H64 + A8 quantization into dynamic SMEM.
// Precondition: K <= S4G64_INLINE_MAX_K, dynamic SMEM = s4g64_inline_smem_bytes(NW, K).
// Grid: dim3(n_slabs_m, USE_ID ? n_ids : 1), Block: NW * 32.
template <int NW, bool USE_ID, bool L2_EF = true>
__global__ void __launch_bounds__(NW * 32, (NW == 8) ? 6 : 8)
k_s4g64_gemv_t1_inline(
        const void *  __restrict__ w_data,
        const float * __restrict__ src1,
        float *       __restrict__ y_out,
        int           M,
        int           K,
        int           ne11,
        int           n_exp,
        int64_t       s11,
        int64_t       exp_w_stride_bytes,
        const char *  __restrict__ ids_data,
        int64_t       ids_nb0,
        int64_t       y_nb1_f32,
        uint64_t      seed,
        int64_t       g64_offset,
        float         tensor_scale) {
    static_assert(NW == 4 || NW == 8, "NW must be 4 or 8");

    const int n_units   = K >> 6;
    const int n_slabs_m = (M + 15) >> 4;
    const int slab_idx  = blockIdx.x;
    if (slab_idx >= n_slabs_m) {
        return;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float *   x_src    = src1;
    float *         y_dst    = y_out;
    const uint8_t * exp_base = (const uint8_t *) w_data;

    if constexpr (USE_ID) {
        const int ii     = blockIdx.y;
        const int exp_id = *(const int *) (ids_data + (size_t) ii * ids_nb0);
        y_dst = y_out + (int64_t) ii * y_nb1_f32;
        if (exp_id < 0 || exp_id >= n_exp) {
            if (warp == 0 && lane < 16) {
                const int row = slab_idx * 16 + lane;
                if (row < M) y_dst[row] = 0.0f;
            }
            return;
        }
        const int i11 = ii % ne11;
        x_src    = src1 + (int64_t) i11 * s11;
        exp_base = (const uint8_t *) w_data + (size_t) exp_id * exp_w_stride_bytes;
    }

    extern __shared__ uint8_t sm_raw[];
    float *       s_red  = reinterpret_cast<float *>(sm_raw);
    float *       s_xs   = s_red + NW * 16;
    const int     xs_pad = (n_units + 3) & ~3;
    int8_t *      s_xq   = reinterpret_cast<int8_t *>(s_xs + xs_pad);

    // Inline D*H64 + symmetric A8 quantization into SMEM (matches k_s4g64_write_a8 bit-for-bit)
    constexpr int N_HW = NW * 2;
    const int      hw      = tid >> 4;
    const int      l16     = tid & 15;
    const uint32_t hw_mask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;

    for (int u = hw; u < n_units; u += N_HW) {
        const uint64_t d_bits = s4g64_dev_d64_bits(seed, g64_offset + u);
        const float4   in     = s4g64_load_f4_safe(x_src + (size_t) u * 64 + 4 * l16);
        float v[4];
        s4g64_halfwarp_d_fwht64(in, d_bits, l16, v);

        const bool bad_local = (!isfinite(v[0]) || !isfinite(v[1]) || !isfinite(v[2]) || !isfinite(v[3]));
        const bool bad_any   = (__ballot_sync(hw_mask, bad_local) != 0u);

        const float local_max = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        const float amax      = bad_any ? 0.0f : s4g64_halfwarp_reduce_max(local_max);

        uint32_t pk    = 0u;
        float    scale = 0.0f;
        if (!bad_any && amax > 0.0f) {
            scale = amax * (1.0f / 127.0f);
            const float inv = 127.0f / amax;
            int q0 = __float2int_rn(v[0] * inv); q0 = max(-127, min(127, q0));
            int q1 = __float2int_rn(v[1] * inv); q1 = max(-127, min(127, q1));
            int q2 = __float2int_rn(v[2] * inv); q2 = max(-127, min(127, q2));
            int q3 = __float2int_rn(v[3] * inv); q3 = max(-127, min(127, q3));
            pk = ((uint32_t) (uint8_t) (int8_t) q0) |
                 (((uint32_t) (uint8_t) (int8_t) q1) << 8) |
                 (((uint32_t) (uint8_t) (int8_t) q2) << 16) |
                 (((uint32_t) (uint8_t) (int8_t) q3) << 24);
        }
        *reinterpret_cast<uint32_t *>(s_xq + (size_t) u * 64 + 4 * l16) = pk;
        if (l16 == 0) {
            s_xs[u] = scale;
        }
    }
    __syncthreads();

    // Direct dp4a GEMV over canonical 544 B S4G64 units (lane 0..15 = h0 rows 0..15, lane 16..31 = h1 rows 0..15)
    const int       h          = lane >> 4;
    const size_t    slab_bytes = (size_t) n_units * S4G64_UNIT_BYTES;
    const uint8_t * slab_ptr   = exp_base + (size_t) slab_idx * slab_bytes;
    const uint64_t  w_policy   = L2_EF ? s4g64_l2_evict_first() : 0ull;

    float acc = 0.0f;
#pragma unroll 2
    for (int u = warp; u < n_units; u += NW) {
        const uint8_t * up = slab_ptr + (size_t) u * S4G64_UNIT_BYTES;
        const uint4     w4 = s4g64_ldg_u4_stream<L2_EF>(((const uint4 *) (up + S4G64_SCALE_BYTES)) + lane, w_policy);
        const float     sw = (lane < 16) ? __half2float(__ushort_as_half(
            s4g64_ldg_u16_stream<L2_EF>(((const uint16_t *) up) + lane, w_policy))) : 0.0f;
        const float     sx = (lane < 16) ? s_xs[u] : 0.0f;

        const uint4 xe = *reinterpret_cast<const uint4 *>(s_xq + (size_t) u * 64 + h * 32);
        const uint4 xo = *reinterpret_cast<const uint4 *>(s_xq + (size_t) u * 64 + h * 32 + 16);

        uint32_t we0, wo0, we1, wo1, we2, wo2, we3, wo3;
        s4g64_unpack_s4_to_s8(w4.x, we0, wo0);
        s4g64_unpack_s4_to_s8(w4.y, we1, wo1);
        s4g64_unpack_s4_to_s8(w4.z, we2, wo2);
        s4g64_unpack_s4_to_s8(w4.w, we3, wo3);

        int idot = 0;
        idot = s4g64_dp4a(we0, xe.x, idot);
        idot = s4g64_dp4a(we1, xe.y, idot);
        idot = s4g64_dp4a(we2, xe.z, idot);
        idot = s4g64_dp4a(we3, xe.w, idot);
        idot = s4g64_dp4a(wo0, xo.x, idot);
        idot = s4g64_dp4a(wo1, xo.y, idot);
        idot = s4g64_dp4a(wo2, xo.z, idot);
        idot = s4g64_dp4a(wo3, xo.w, idot);

        const int idot_full = idot + __shfl_down_sync(0xffffffffu, idot, 16);
        if (lane < 16) {
            acc = fmaf((float) idot_full, sw * sx, acc);
        }
    }

    if (lane < 16) {
        s_red[warp * 16 + lane] = acc;
    }
    __syncthreads();

    if (warp == 0 && lane < 16) {
        float sum = s_red[lane];
#pragma unroll
        for (int w = 1; w < NW; ++w) {
            sum += s_red[w * 16 + lane];
        }
        const int row = slab_idx * 16 + lane;
        if (row < M) {
            y_dst[row] = (tensor_scale == 1.0f) ? sum : (sum * tensor_scale);
        }
    }
}

// Shared dp4a K-loop helper for pre-quantized A8 activations across K_NT in {1, 2, 3, 4} tokens.
template <int NW, int K_NT, bool L2_EF>
static __device__ __forceinline__ void s4g64_gemv_dp4a_kloop(
        const uint8_t * __restrict__ slab_ptr,
        const int8_t *  __restrict__ x_q,
        const float *   __restrict__ xs,
        int             n_units,
        int             K,
        int             xs_stride,
        const int       (&tok_act)[K_NT],
        int             warp,
        int             lane,
        uint64_t        w_policy,
        float           (&acc)[K_NT]) {
    const int h = lane >> 4;
#pragma unroll
    for (int nt = 0; nt < K_NT; ++nt) {
        acc[nt] = 0.0f;
    }
    auto step_u = [&](int u) {
        const uint8_t * up = slab_ptr + (size_t) u * S4G64_UNIT_BYTES;
        const uint4     w4 = s4g64_ldg_u4_stream<L2_EF>(((const uint4 *) (up + S4G64_SCALE_BYTES)) + lane, w_policy);
        const float     sw = (lane < 16) ? __half2float(__ushort_as_half(
            s4g64_ldg_u16_stream<L2_EF>(((const uint16_t *) up) + lane, w_policy))) : 0.0f;

        uint32_t we0, wo0, we1, wo1, we2, wo2, we3, wo3;
        s4g64_unpack_s4_to_s8(w4.x, we0, wo0);
        s4g64_unpack_s4_to_s8(w4.y, we1, wo1);
        s4g64_unpack_s4_to_s8(w4.z, we2, wo2);
        s4g64_unpack_s4_to_s8(w4.w, we3, wo3);

#pragma unroll
        for (int nt = 0; nt < K_NT; ++nt) {
            const int act = tok_act[nt];
            if (act >= 0) {
                const int8_t * xbase = x_q + (size_t) act * K + (size_t) u * 64 + h * 32;
                const uint4    xe    = __ldg((const uint4 *) (xbase));
                const uint4    xo    = __ldg((const uint4 *) (xbase + 16));
                const float    sx    = (lane < 16) ? __ldg(&xs[(size_t) u * xs_stride + act]) : 0.0f;

                int idot = 0;
                idot = s4g64_dp4a(we0, xe.x, idot);
                idot = s4g64_dp4a(we1, xe.y, idot);
                idot = s4g64_dp4a(we2, xe.z, idot);
                idot = s4g64_dp4a(we3, xe.w, idot);
                idot = s4g64_dp4a(wo0, xo.x, idot);
                idot = s4g64_dp4a(wo1, xo.y, idot);
                idot = s4g64_dp4a(wo2, xo.z, idot);
                idot = s4g64_dp4a(wo3, xo.w, idot);

                const int idot_full = idot + __shfl_down_sync(0xffffffffu, idot, 16);
                if (lane < 16) {
                    acc[nt] = fmaf((float) idot_full, sw * sx, acc[nt]);
                }
            }
        }
    };
    if constexpr (K_NT == 1) {
#pragma unroll 2
        for (int u = warp; u < n_units; u += NW) {
            step_u(u);
        }
    } else {
#pragma unroll 1
        for (int u = warp; u < n_units; u += NW) {
            step_u(u);
        }
    }
}

// Pre-quantized A8 direct dp4a GEMV for T=1..4:
//   MODE = 0 : Dense MUL_MAT (N = NT in 1..4)
//   MODE = 1 : Direct T=1 MoE MUL_MAT_ID (NT = 1, reads ids directly, zero ids_helper)
//   MODE = 2 : Bucketed idmap MoE MUL_MAT_ID (NT = 4 max, bn = 4, exact per-tile 1..4 dispatch)
template <int NW, int NT, int MODE, bool L2_EF = true>
__global__ void __launch_bounds__(NW * 32, (NW == 8) ? ((NT > 1) ? 4 : 6) : 8)
k_s4g64_gemv_dp4a(
        const void *   __restrict__ w_data,
        const int8_t * __restrict__ x_q,
        const float *  __restrict__ xs,
        float *        __restrict__ y_out,
        int            M,
        int            K,
        int            ne11,
        int            n_exp,
        int            xs_stride,
        int64_t        exp_w_stride_bytes,
        const char *   __restrict__ ids_data,
        int64_t        ids_nb0,
        int64_t        y_nb1_f32,
        S4g64IdMap     idmap,
        float          tensor_scale) {
    static_assert(NW == 4 || NW == 8, "NW must be 4 or 8");
    static_assert(NT >= 1 && NT <= 4, "NT must be 1..4");
    static_assert(MODE >= 0 && MODE <= 2, "MODE must be 0, 1, or 2");

    const int n_units   = K >> 6;
    const int n_slabs_m = (M + 15) >> 4;
    const int slab_idx  = blockIdx.x;
    if (slab_idx >= n_slabs_m) {
        return;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int exp_id   = 0;
    int tile_off = 0;
    int n_valid  = NT;

    if constexpr (MODE == 1) {
        const int ii = blockIdx.y;
        exp_id = *(const int *) (ids_data + (size_t) ii * ids_nb0);
        if (exp_id < 0 || exp_id >= n_exp) {
            if (warp == 0 && lane < 16) {
                const int row = slab_idx * 16 + lane;
                if (row < M) y_out[(int64_t) ii * y_nb1_f32 + row] = 0.0f;
            }
            return;
        }
        n_valid = 1;
    } else if constexpr (MODE == 2) {
        const int n_tiles = idmap.hdr[0];
        const int tile_n  = blockIdx.y;
        if (tile_n >= n_tiles) {
            return;
        }
        exp_id   = idmap.tile_exp[tile_n];
        tile_off = idmap.tile_off[tile_n];
        n_valid  = idmap.tile_cnt[tile_n];
        if (exp_id < 0) {
            if (warp == 0 && lane < 16) {
                const int row = slab_idx * 16 + lane;
                if (row < M) {
                    for (int nt = 0; nt < n_valid; ++nt) {
                        y_out[idmap.pair_y[tile_off + nt] + row] = 0.0f;
                    }
                }
            }
            return;
        }
    }

    const size_t    slab_bytes = (size_t) n_units * S4G64_UNIT_BYTES;
    const uint8_t * exp_base   = (const uint8_t *) w_data + ((MODE != 0) ? (size_t) exp_id * exp_w_stride_bytes : 0u);
    const uint8_t * slab_ptr   = exp_base + (size_t) slab_idx * slab_bytes;
    const uint64_t  w_policy   = L2_EF ? s4g64_l2_evict_first() : 0ull;

    __shared__ float s_red[NW][NT][16];

    if constexpr (MODE == 2) {
        if (n_valid == 1) {
            int tok1[1] = { idmap.pair_act[tile_off] };
            float a1[1];
            s4g64_gemv_dp4a_kloop<NW, 1, L2_EF>(slab_ptr, x_q, xs, n_units, K, xs_stride, tok1, warp, lane, w_policy, a1);
            if (lane < 16) s_red[warp][0][lane] = a1[0];
        } else if (n_valid == 2) {
            int tok2[2] = { idmap.pair_act[tile_off + 0], idmap.pair_act[tile_off + 1] };
            float a2[2];
            s4g64_gemv_dp4a_kloop<NW, 2, L2_EF>(slab_ptr, x_q, xs, n_units, K, xs_stride, tok2, warp, lane, w_policy, a2);
            if (lane < 16) { s_red[warp][0][lane] = a2[0]; s_red[warp][1][lane] = a2[1]; }
        } else if (n_valid == 3) {
            int tok3[3] = { idmap.pair_act[tile_off + 0], idmap.pair_act[tile_off + 1], idmap.pair_act[tile_off + 2] };
            float a3[3];
            s4g64_gemv_dp4a_kloop<NW, 3, L2_EF>(slab_ptr, x_q, xs, n_units, K, xs_stride, tok3, warp, lane, w_policy, a3);
            if (lane < 16) { s_red[warp][0][lane] = a3[0]; s_red[warp][1][lane] = a3[1]; s_red[warp][2][lane] = a3[2]; }
        } else {
            int tok4[4] = {
                idmap.pair_act[tile_off + 0], idmap.pair_act[tile_off + 1],
                idmap.pair_act[tile_off + 2], idmap.pair_act[tile_off + 3]
            };
            float a4[4];
            s4g64_gemv_dp4a_kloop<NW, 4, L2_EF>(slab_ptr, x_q, xs, n_units, K, xs_stride, tok4, warp, lane, w_policy, a4);
            if (lane < 16) {
                s_red[warp][0][lane] = a4[0]; s_red[warp][1][lane] = a4[1];
                s_red[warp][2][lane] = a4[2]; s_red[warp][3][lane] = a4[3];
            }
        }
    } else {
        int tok_act[NT];
        if constexpr (MODE == 1) {
            tok_act[0] = (int) blockIdx.y % ne11;
        } else {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                tok_act[nt] = nt;
            }
        }
        float acc[NT];
        s4g64_gemv_dp4a_kloop<NW, NT, L2_EF>(slab_ptr, x_q, xs, n_units, K, xs_stride, tok_act, warp, lane, w_policy, acc);
        if (lane < 16) {
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                s_red[warp][nt][lane] = acc[nt];
            }
        }
    }
    __syncthreads();

    if (warp == 0 && lane < 16) {
        const int row = slab_idx * 16 + lane;
        if (row < M) {
            if constexpr (MODE == 0) {
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    float sum = s_red[0][nt][lane];
#pragma unroll
                    for (int w = 1; w < NW; ++w) sum += s_red[w][nt][lane];
                    y_out[(size_t) nt * M + row] = (tensor_scale == 1.0f) ? sum : (sum * tensor_scale);
                }
            } else if constexpr (MODE == 1) {
                float sum = s_red[0][0][lane];
#pragma unroll
                for (int w = 1; w < NW; ++w) sum += s_red[w][0][lane];
                y_out[(int64_t) blockIdx.y * y_nb1_f32 + row] = (tensor_scale == 1.0f) ? sum : (sum * tensor_scale);
            } else {
                for (int nt = 0; nt < n_valid; ++nt) {
                    float sum = s_red[0][nt][lane];
#pragma unroll
                    for (int w = 1; w < NW; ++w) sum += s_red[w][nt][lane];
                    y_out[idmap.pair_y[tile_off + nt] + row] = (tensor_scale == 1.0f) ? sum : (sum * tensor_scale);
                }
            }
        }
    }
}

// K2/K3: W4A8 Decode & Verify kernel for T = 5..32 (WT = 1..4 eight-token tiles, single-pass over W)
//   - BM in {16, 32, 64}: NW = BM / 16 warps per CTA
//   - Activations staged ONCE in SMEM per CTA with stride 80 B (20 banks/tok -> 0 bank conflicts on LDS.32)
//   - Weights double-buffered per warp via cp.async.cg.16 (with optional L2::evict_first streaming hints)
//   - Deterministic Split-K supported with balanced partition & zero-filled empty-split safety
template <int BM, int WT, bool USE_ID, bool L2_EF = true>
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

    int u_start = 0, u_end = 0;
    s4g64_splitk_range(n_units, split_k, sk_idx, u_start, u_end);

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
    const uint64_t  w_policy    = L2_EF ? s4g64_l2_evict_first() : 0ull;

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
            s4g64_warp_cp_async_unit_stream<L2_EF>(&sm.w[stage][warp], my_slab_ptr + (size_t) u * S4G64_UNIT_BYTES, lane, w_policy);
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

    if (u_start < u_end && (!USE_ID || exp_id >= 0)) {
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
                    c[nt][0] = 0;
                    c[nt][1] = 0;
                    c[nt][2] = 0;
                    c[nt][3] = 0;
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
                    s4g64_epilogue_i2fp_mma(c[nt], s0, s1, sx0, sx1, acc[nt]);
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
template <bool USE_ID, bool L2_EF = true>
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

    int u_start = 0, u_end = 0;
    s4g64_splitk_range(n_units, split_k, sk_idx, u_start, u_end);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1; // 0..1 -> 2 slabs
    const int wn   = warp & 1;  // 0..1 -> 4 n8 tiles
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const uint8_t * exp_base = (const uint8_t *) w_data + ((USE_ID && exp_id >= 0) ? (size_t) exp_id * exp_w_stride_bytes : 0u);
    const size_t    slab_bytes = (size_t) n_units * S4G64_UNIT_BYTES;
    const uint64_t  w_policy   = L2_EF ? s4g64_l2_evict_first() : 0ull;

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
            s4g64_warp_cp_async_unit_stream<L2_EF>(&sm.w[stage][warp], exp_base + (size_t) s_idx * slab_bytes + (size_t) u * S4G64_UNIT_BYTES, lane, w_policy);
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

    if (u_start < u_end && (!USE_ID || exp_id >= 0)) {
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
                        c[nt][0] = 0;
                        c[nt][1] = 0;
                        c[nt][2] = 0;
                        c[nt][3] = 0;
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
                        s4g64_epilogue_i2fp_mma(c[nt], s0, s1, sx0, sx1, acc[m][nt]);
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
template <int WT, bool L2_EF = true>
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
    const uint64_t  w_policy    = L2_EF ? s4g64_l2_evict_first() : 0ull;

    struct __align__(16) SmemA16 {
        S4g64SmemUnit w[2][NW];
        __half        x[2][BN][XF16_STRIDE];
        float         xs[2][BN];
    };
    __shared__ SmemA16 sm;

    auto issue_stage = [&](int stage, int u) {
        if (slab_valid) {
            s4g64_warp_cp_async_unit_stream<L2_EF>(&sm.w[stage][warp], my_slab_ptr + (size_t) u * S4G64_UNIT_BYTES, lane, w_policy);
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
                int c[4] = { 0, 0, 0, 0 };
                uint32_t b[2];
                b[0] = sm.x[cur][nt * 8 + g][t];
                b[1] = sm.x[cur][nt * 8 + g][4 + t];
                s4g64_mma_m16n8k64_s4(c, a, b, c);
                const float sx0 = sm.xs[cur][nt * 8 + 2 * t + 0];
                const float sx1 = sm.xs[cur][nt * 8 + 2 * t + 1];
                s4g64_epilogue_i2fp_mma(c, s0, s1, sx0, sx1, acc[nt]);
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
