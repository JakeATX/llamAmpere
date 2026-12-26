#include "ai8-coop128.cuh"
#include "s4g64-verify-ldg.cuh"
#include "ai8h-common.cuh"
#include "ai8h-igemm-glue.cuh"
#include "ggml-defaults.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <algorithm>

namespace {

static std::atomic<uint64_t> g_ai8h_coop_fire[2] = { {0}, {0} };

static inline bool env_flag_on(const char * name, bool default_on) {
    const char * v = std::getenv(name);
    if (!v || !*v) return default_on;
    return std::atoi(v) != 0;
}

static inline int env_splitk_override() {
    const char * v = std::getenv("GGML_CUDA_AI8H_SPLITK");
    if (!v || !*v) return 0;
    const int s = std::atoi(v);
    return (s < 1) ? 1 : (s > 8 ? 8 : s);
}

// GGML_CUDA_AI8H_SK_WIDE=<cap> (default 0 = cap 4 in code; the muse-glimmer row of common/arch-defaults.cpp sets 26,
// =0 there turns it off): wider split-K for small-M dense shapes
// (6656 -> 256 attn_k / attn_v run 32 CTAs at cap 4). Large shapes keep split <= 4 by the warp target.
static inline int env_splitk_wide_cap() {
    static const int v = [] {
        const char * e = std::getenv("GGML_CUDA_AI8H_SK_WIDE");
        const int c = (e && *e) ? std::atoi(e) : 0;
        return c < 0 ? 0 : (c > 32 ? 32 : c);
    }();
    return v;
}

// GGML_CUDA_AI8H_SK_MINU=<n> (default 3; muse-glimmer row: 2): smallest number of 128-K units per split under SK_WIDE
// (attn_k/attn_v K=6656 = 52 units: minu 3 caps the split at 17, minu 2 at 26, minu 1 at 52)
static inline int env_splitk_min_units() {
    static const int v = [] {
        const char * e = std::getenv("GGML_CUDA_AI8H_SK_MINU");
        const int c = (e && *e) ? std::atoi(e) : 3;
        return c < 1 ? 1 : (c > 8 ? 8 : c);
    }();
    return v;
}

static inline int env_tile_override() {
    const char * v = std::getenv("GGML_CUDA_AI8H_TILE");
    if (!v || !*v) return 0;
    if (std::strcmp(v, "128x64")  == 0) return 1;
    if (std::strcmp(v, "64x128")  == 0) return 2;
    if (std::strcmp(v, "128x128") == 0) return 3;
    if (std::strcmp(v, "64x32")   == 0) return 4;
    if (std::strcmp(v, "64x16")   == 0) return 5;
    if (std::strcmp(v, "32x32")   == 0) return 6;
    if (std::strcmp(v, "32x16")   == 0) return 7;
    if (std::strcmp(v, "64x64")   == 0) return 8;
    return 0;
}

static __device__ __forceinline__ void ai8h_ldmatrix_x4(uint32_t (&r)[4], const void * smem_ptr) {
#if __CUDA_ARCH__ >= 750
    const uint32_t s = (uint32_t) __cvta_generic_to_shared(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
#else
    (void) smem_ptr;
    r[0] = r[1] = r[2] = r[3] = 0;
#endif
}

static __device__ __forceinline__ int8_t ai8h_quant_s8_dev(float v, float inv_d) {
    int q = __float2int_rn(v * inv_d);
    if (q >  127) q =  127;
    if (q < -127) q = -127;
    return (int8_t) q;
}

static __device__ __forceinline__ uint32_t ai8h_pack4_i8(int8_t a0, int8_t a1, int8_t a2, int8_t a3) {
    return ((uint32_t) (uint8_t) a0) |
           (((uint32_t) (uint8_t) a1) << 8) |
           (((uint32_t) (uint8_t) a2) << 16) |
           (((uint32_t) (uint8_t) a3) << 24);
}

// Fused Hadamard rotation + int8 activation quantization (A8_H_s128 default or A8_H_s32).
// x_s is stored transposed as [K / ACT_SPAN, xs_stride] (xs_stride >= N_tot, multiple of 4)
// so k_ai8h_coop reads activation scales with a single base pointer and coalesced LDG.64 in dense.
template <int RB, int ACT_SPAN>
__global__ void k_ai8h_rot_quant_act(
        const float * __restrict__ src,
        int8_t *      __restrict__ x_q,
        float *       __restrict__ x_s,
        int K,
        int ne11,
        int ne12,
        int N_tot,
        int xs_stride,
        int64_t s11,
        int64_t s12,
        int64_t s13) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    const int b0      = warp_id * RB;
    const int t       = blockIdx.y;
    if (b0 >= K || t >= N_tot) {
        return;
    }

    int64_t src_off;
    if ((N_tot <= ne11 && s11 == (int64_t) K) ||
        (s11 == (int64_t) K && s12 == (int64_t) ne11 * K && s13 == (int64_t) ne11 * ne12 * K)) {
        src_off = (int64_t) t * K;
    } else {
        const int i11 = t % ne11;
        const int rem = t / ne11;
        const int i12 = rem % ne12;
        const int i13 = rem / ne12;
        src_off = (int64_t) i11 * s11 + (int64_t) i12 * s12 + (int64_t) i13 * s13;
    }

    const float * xp = src + src_off + b0;
    constexpr int VPT    = RB / 32; // 4 or 8
    constexpr float NORM = (RB == 256) ? 0.0625f : 0.08838834764831844f;

    float v[VPT];
    const bool aligned16 = ((((uintptr_t) xp) & 15u) == 0u);
    if constexpr (VPT == 4) {
        const float4 f4 = aligned16
            ? *((const float4 *) (xp + 4 * lane))
            : make_float4(xp[4 * lane + 0], xp[4 * lane + 1], xp[4 * lane + 2], xp[4 * lane + 3]);
        v[0] = f4.x * ai8h_sign_mult(4 * lane + 0);
        v[1] = f4.y * ai8h_sign_mult(4 * lane + 1);
        v[2] = f4.z * ai8h_sign_mult(4 * lane + 2);
        v[3] = f4.w * ai8h_sign_mult(4 * lane + 3);
    } else {
        const float4 f4a = aligned16
            ? *((const float4 *) (xp + 8 * lane + 0))
            : make_float4(xp[8 * lane + 0], xp[8 * lane + 1], xp[8 * lane + 2], xp[8 * lane + 3]);
        const float4 f4b = aligned16
            ? *((const float4 *) (xp + 8 * lane + 4))
            : make_float4(xp[8 * lane + 4], xp[8 * lane + 5], xp[8 * lane + 6], xp[8 * lane + 7]);
        v[0] = f4a.x * ai8h_sign_mult(8 * lane + 0);
        v[1] = f4a.y * ai8h_sign_mult(8 * lane + 1);
        v[2] = f4a.z * ai8h_sign_mult(8 * lane + 2);
        v[3] = f4a.w * ai8h_sign_mult(8 * lane + 3);
        v[4] = f4b.x * ai8h_sign_mult(8 * lane + 4);
        v[5] = f4b.y * ai8h_sign_mult(8 * lane + 5);
        v[6] = f4b.z * ai8h_sign_mult(8 * lane + 6);
        v[7] = f4b.w * ai8h_sign_mult(8 * lane + 7);
    }

    ai8h_warp_fwht<RB>(v, lane);

    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < VPT; ++i) {
        v[i] *= NORM;
        amax = fmaxf(amax, fabsf(v[i]));
    }

    constexpr int GROUP_LANES = ACT_SPAN / VPT;
#pragma unroll
    for (int m = 1; m < GROUP_LANES; m <<= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));
    }

    // Fold constant 1/16 sub-scale divisor into Xs at 0 extra instructions in k_ai8h_coop
    const float scale = amax * (1.0f / (127.0f * 16.0f));
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int8_t * qp = x_q + (size_t) t * K + b0;
    if constexpr (VPT == 4) {
        const uint32_t pk = ai8h_pack4_i8(
            ai8h_quant_s8_dev(v[0], inv_d),
            ai8h_quant_s8_dev(v[1], inv_d),
            ai8h_quant_s8_dev(v[2], inv_d),
            ai8h_quant_s8_dev(v[3], inv_d));
        *((uint32_t *) (qp + 4 * lane)) = pk;
    } else {
        const uint32_t pk0 = ai8h_pack4_i8(
            ai8h_quant_s8_dev(v[0], inv_d),
            ai8h_quant_s8_dev(v[1], inv_d),
            ai8h_quant_s8_dev(v[2], inv_d),
            ai8h_quant_s8_dev(v[3], inv_d));
        const uint32_t pk1 = ai8h_pack4_i8(
            ai8h_quant_s8_dev(v[4], inv_d),
            ai8h_quant_s8_dev(v[5], inv_d),
            ai8h_quant_s8_dev(v[6], inv_d),
            ai8h_quant_s8_dev(v[7], inv_d));
        *((uint2 *) (qp + 8 * lane)) = make_uint2(pk0, pk1);
    }

    if ((lane & (GROUP_LANES - 1)) == 0) {
        const int g_in_rb = lane / GROUP_LANES;
        const int g_idx   = b0 / ACT_SPAN + g_in_rb;
        x_s[(size_t) g_idx * xs_stride + t] = scale;
    }
}

static inline void launch_rot_quant_act(
        const float * src,
        int8_t *      x_q,
        float *       x_s,
        int K,
        int ne11,
        int ne12,
        int N_tot,
        int xs_stride,
        int64_t s11,
        int64_t s12,
        int64_t s13,
        int act_span,
        cudaStream_t stream) {
    const int rb = (K % 256 == 0) ? 256 : 128;
    const int n_blocks_k = K / rb;
    constexpr int WARPS = 4;
    const dim3 grid((n_blocks_k + WARPS - 1) / WARPS, N_tot);
    const dim3 block(32 * WARPS);
    if (rb == 256) {
        if (act_span == 128) {
            k_ai8h_rot_quant_act<256, 128><<<grid, block, 0, stream>>>(src, x_q, x_s, K, ne11, ne12, N_tot, xs_stride, s11, s12, s13);
        } else {
            k_ai8h_rot_quant_act<256, 32><<<grid, block, 0, stream>>>(src, x_q, x_s, K, ne11, ne12, N_tot, xs_stride, s11, s12, s13);
        }
    } else {
        if (act_span == 128) {
            k_ai8h_rot_quant_act<128, 128><<<grid, block, 0, stream>>>(src, x_q, x_s, K, ne11, ne12, N_tot, xs_stride, s11, s12, s13);
        } else {
            k_ai8h_rot_quant_act<128, 32><<<grid, block, 0, stream>>>(src, x_q, x_s, K, ne11, ne12, N_tot, xs_stride, s11, s12, s13);
        }
    }
}

// Deterministic vectorized split-K reduction: Y[i] = sum_{k=0..sk-1} y_part[k * total + i].
__global__ void k_ai8h_splitk_reduce(
        const float * __restrict__ y_part,
        float *       __restrict__ Y,
        int total_f4,
        int sk) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_f4) {
        return;
    }
    const float4 * src4 = (const float4 *) y_part;
    float4 acc = src4[idx];
    for (int k = 1; k < sk; ++k) {
        const float4 v = src4[(size_t) k * total_f4 + idx];
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    ((float4 *) Y)[idx] = acc;
}

// Device route map for MUL_MAT_ID
struct Ai8hIdMap {
    int *     hdr;       // [2]: hdr[0] = n_tiles
    int *     tile_exp;  // [max_tiles] (-1 for invalid-ID routes that must be zeroed in Y)
    int *     tile_off;  // [max_tiles]
    int *     tile_cnt;  // [max_tiles]
    int *     pair_act;  // [n_routes]  packed column index in X_q/X_s
    int64_t * pair_y;    // [n_routes]  packed float offset (slot * y_nb1_f32 + tok * y_nb2_f32)
};

static inline size_t ai8h_idmap_ints(int max_tiles, int n_routes) {
    return (size_t) 2 + (size_t) max_tiles * 3 + (size_t) n_routes * 3 + 4; // room for aligned int64_t pair_y
}

__global__ void k_ai8h_ids_helper(
        const char * __restrict__ ids,
        int64_t ids_nb0,
        int64_t ids_nb1,
        int n_ids,
        int n_tok,
        int ne11,
        int n_exp,
        int bn,
        int64_t y_nb1_f32,
        int64_t y_nb2_f32,
        Ai8hIdMap out) {
    extern __shared__ int smem_id[];
    int * s_cnt = smem_id;                // [n_exp + 1]
    int * s_off = smem_id + (n_exp + 1);  // [n_exp + 1]

    const int tid = threadIdx.x;
    const int n_routes = n_ids * n_tok;
    for (int e = tid; e <= n_exp; e += blockDim.x) {
        s_cnt[e] = 0;
    }
    __syncthreads();

    for (int r = tid; r < n_routes; r += blockDim.x) {
        const int s = r % n_ids;
        const int t = r / n_ids;
        const int32_t raw_e = *(const int32_t *) (ids + (int64_t) s * ids_nb0 + (int64_t) t * ids_nb1);
        const int b = (raw_e >= 0 && raw_e < n_exp) ? raw_e : n_exp;
        atomicAdd(&s_cnt[b], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int cur_off   = 0;
        int cur_tiles = 0;
        for (int b = 0; b <= n_exp; ++b) {
            const int cnt = s_cnt[b];
            s_off[b] = cur_off;
            if (cnt > 0) {
                const int exp_val = (b < n_exp) ? b : -1;
                for (int c0 = 0; c0 < cnt; c0 += bn) {
                    const int tc = min(bn, cnt - c0);
                    out.tile_exp[cur_tiles] = exp_val;
                    out.tile_off[cur_tiles] = cur_off + c0;
                    out.tile_cnt[cur_tiles] = tc;
                    ++cur_tiles;
                }
                cur_off += cnt;
            }
        }
        out.hdr[0] = cur_tiles;
        out.hdr[1] = cur_off;
    }
    __syncthreads();

    for (int r = tid; r < n_routes; r += blockDim.x) {
        const int s = r % n_ids;
        const int t = r / n_ids;
        const int32_t raw_e = *(const int32_t *) (ids + (int64_t) s * ids_nb0 + (int64_t) t * ids_nb1);
        const int b   = (raw_e >= 0 && raw_e < n_exp) ? raw_e : n_exp;
        const int pos = atomicAdd(&s_off[b], 1);
        const int act_col = t * ne11 + (s % ne11);
        out.pair_act[pos] = act_col;
        out.pair_y[pos]   = (int64_t) s * y_nb1_f32 + (int64_t) t * y_nb2_f32;
    }
}

// [AI8H-KVF] up to AI8H_SEG_MAX dense AI8H matmuls that read one quantized activation, run as ONE launch (SEG > 0).
// Member s owns CTAs [cta0[s], cta0[s+1]): tile_m = b % tm[s], split slice = b / tm[s] (sk[s] slices, the same balanced
// unit ranges the single launch uses), so every partial sum is the one the separate launch computes.
// SEG = 1: partials go to y[s] and one k_ai8h_splitk_reduce_seg launch sums them (k = 0..sk-1, the reduce kernel's order).
// SEG = 2: the last CTA of each (member, tile_m) sums the slices in the same order inside the kernel (no reduce launch);
// ctr[ctr0[s] + tile_m] counts arrivals and is reset to 0 by that last CTA.
#define AI8H_SEG_MAX 4
struct Ai8hSegs {
    const void * w[AI8H_SEG_MAX];
    float *      y[AI8H_SEG_MAX];    // split-K partials (sk > 1) or the output (sk == 1)
    float *      dst[AI8H_SEG_MAX];  // final output
    int          M[AI8H_SEG_MAX];
    int          tm[AI8H_SEG_MAX];   // M tiles
    int          sk[AI8H_SEG_MAX];
    int          ctr0[AI8H_SEG_MAX];
    int          cta0[AI8H_SEG_MAX + 1];
    int          n;
    int *        ctr;
};

template <int BM, int BN, int WARP_M, int WARP_N, int ACT_SPAN, bool IS_ID, int MIN_CTAS_PER_SM, int SEG = 0>
__global__ void __launch_bounds__(32 * WARP_M * WARP_N, MIN_CTAS_PER_SM)
k_ai8h_coop(
        const void *   __restrict__ w_base,
        const int8_t * __restrict__ Xq,
        const float *  __restrict__ Xs,
        float *        __restrict__ Y_in,
        int M_in,
        int K,
        int N_tot,
        int xs_stride,
        int64_t w_exp_stride_bytes,
        Ai8hIdMap idmap,
        Ai8hSegs segs) {
    constexpr int STAGES  = 2;
    constexpr int THREADS = 32 * WARP_M * WARP_N;
    constexpr int W_SLABS = BM / 16;
    constexpr int MT      = W_SLABS / WARP_M;
    constexpr int NT      = BN / (8 * WARP_N);
    static_assert(W_SLABS * 16 == BM, "BM must be 16 * W_SLABS");
    static_assert(MT * WARP_M == W_SLABS, "W_SLABS divisible by WARP_M");
    static_assert(NT * 8 * WARP_N == BN, "BN divisible by 8 * WARP_N");
    static_assert((NT & 1) == 0, "NT must be even for ldmatrix.x4 B pairs");

    struct SmemTile {
        Ai8hSmemUnit w[STAGES][W_SLABS];
        uint4        x[STAGES][BN][8];
    };
    extern __shared__ char smem_raw[];
    SmemTile & smem = *(SmemTile *) smem_raw;

    __shared__ int smem_act_col[IS_ID ? BN : 1];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp / WARP_N;
    const int wn   = warp % WARP_N;
    const int ws0  = wm * MT;
    const int nb0  = wn * NT * 8;

    int tile_m = (int) blockIdx.x;
    int tile_n = (int) blockIdx.y;
    int M      = M_in;
    float * Y  = Y_in;
    int seg_sk = (int) gridDim.z;
    int seg_k  = (int) blockIdx.z;
    int seg    = 0;
    if constexpr (SEG > 0) {
        static_assert(!IS_ID, "segmented launch is dense only");
        int b = (int) blockIdx.x;
        while (seg + 1 < segs.n && b >= segs.cta0[seg + 1]) {
            ++seg;
        }
        b -= segs.cta0[seg];
        tile_m = b % segs.tm[seg];
        seg_k  = b / segs.tm[seg];
        seg_sk = segs.sk[seg];
        tile_n = 0;
        M      = segs.M[seg];
        Y      = segs.y[seg];
        w_base = segs.w[seg];
    }
    if constexpr (!IS_ID && SEG == 0) {
        // Grouped 2D CTA swizzle (GROUP_M = 4): keeps 4 M-tiles of W hot in L2 across all N-tiles.
        if (gridDim.y > 1 && gridDim.x > 1) {
            constexpr int GROUP_M = 4;
            const int linear     = (int) blockIdx.y * (int) gridDim.x + (int) blockIdx.x;
            const int group_ctas = GROUP_M * (int) gridDim.y;
            const int group_id   = linear / group_ctas;
            const int first_m    = group_id * GROUP_M;
            const int gm         = min(GROUP_M, (int) gridDim.x - first_m);
            const int rem        = linear - group_id * group_ctas;
            tile_m = first_m + (rem % gm);
            tile_n = rem / gm;
        }
    }

    const int g0 = tile_m * W_SLABS;
    const int ng = M >> 4;
    if (g0 >= ng) {
        return;
    }

    const uint8_t * w_exp_ptr = (const uint8_t *) w_base;
    int tile_n_valid = 0;
    int dense_n0     = 0;
    int id_off       = 0;

    if constexpr (IS_ID) {
        const int tile_idx = tile_n;
        if (tile_idx >= idmap.hdr[0]) {
            return;
        }
        const int exp = idmap.tile_exp[tile_idx];
        id_off        = idmap.tile_off[tile_idx];
        tile_n_valid  = idmap.tile_cnt[tile_idx];

        if (exp < 0) {
            int64_t * tmp_y = (int64_t *) smem_raw;
            for (int c = tid; c < tile_n_valid; c += THREADS) {
                tmp_y[c] = idmap.pair_y[id_off + c];
            }
            __syncthreads();
            const int rows_left = min(BM, M - g0 * 16);
            const int total_z = tile_n_valid * BM;
            for (int z = tid; z < total_z; z += THREADS) {
                const int c = z / BM;
                const int r = z & (BM - 1);
                if (r < rows_left) {
                    Y[tmp_y[c] + g0 * 16 + r] = 0.0f;
                }
            }
            return;
        }

        w_exp_ptr = (const uint8_t *) w_base + (size_t) exp * w_exp_stride_bytes;
        for (int c = tid; c < BN; c += THREADS) {
            smem_act_col[c] = (c < tile_n_valid) ? idmap.pair_act[id_off + c] : -1;
        }
        __syncthreads();
    } else {
        dense_n0 = tile_n * BN;
        if (dense_n0 >= N_tot) {
            return;
        }
        tile_n_valid = min(BN, N_tot - dense_n0);
    }

    const int n_units = K >> 7;
    int u_begin = 0;
    int u_end   = n_units;
    float * Y_out = Y;
    if constexpr (!IS_ID) {
        if (seg_sk > 1) {
            const int sk   = seg_sk;
            const int k_id = seg_k;
            // Balanced split across sk slices (host clamps sk <= n_units so u_begin < u_end always).
            u_begin = (k_id * n_units) / sk;
            u_end   = ((k_id + 1) * n_units) / sk;
            Y_out   = Y + (size_t) k_id * (size_t) N_tot * M;
        }
    }

    const size_t slab_bytes = (size_t) n_units * sizeof(Ai8hSmemUnit);
    const int group = lane >> 2; // 0..7
    const int tid4  = lane & 3;  // 0..3

    float c_acc[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            c_acc[mt][nt][0] = 0.0f;
            c_acc[mt][nt][1] = 0.0f;
            c_acc[mt][nt][2] = 0.0f;
            c_acc[mt][nt][3] = 0.0f;
        }
    }

    // Precompute scale-load base pointer (only tid < W_SLABS * 4 active: 64 B ds[16] = 4 x 16 B per slab)
    static_assert(W_SLABS * 4 <= THREADS, "W_SLABS*4 header chunks must fit in one pass of THREADS");
    const bool w_scale_active = (tid < W_SLABS * 4);
    const int  w_scale_s      = tid >> 2;
    const int  w_scale_c      = tid & 3;
    const bool w_scale_valid  = w_scale_active && ((g0 + w_scale_s) < ng);
    const uint8_t * w_scale_base = w_scale_valid
        ? (w_exp_ptr + (size_t) (g0 + w_scale_s) * slab_bytes + (size_t) w_scale_c * 16)
        : w_exp_ptr;

    auto issue_stage = [&](int st, int u) {
        const size_t u_off = (size_t) u * sizeof(Ai8hSmemUnit);
        // 1. Packed weight headers ds[16] (W_SLABS * 4 chunks of 16B)
        if (w_scale_active) {
            rq4::cp_async16(&smem.w[st][w_scale_s].ds[w_scale_c * 4],
                            w_scale_valid ? (w_scale_base + u_off) : w_exp_ptr,
                            w_scale_valid);
        }
        // 2. Weight int8 quads (W_SLABS * 128 chunks of 16B) - fully unrolled
        constexpr int W_TOTAL = W_SLABS * 128;
#pragma unroll
        for (int idx = 0; idx < W_TOTAL; idx += THREADS) {
            const int i = idx + tid;
            if (i < W_TOTAL) {
                const int s    = i >> 7;
                const int qidx = i & 127;
                const bool valid = (g0 + s) < ng;
                const uint8_t * src = valid
                    ? (w_exp_ptr + (size_t) (g0 + s) * slab_bytes + u_off + AI8H_SCALE_BYTES + (size_t) qidx * 16)
                    : w_exp_ptr;
                rq4::cp_async16(&((uint4 *) smem.w[st][s].q)[qidx], src, valid);
            }
        }
        // 3. Activation int8 quads (BN * 8 chunks of 16B), XOR-swizzled - fully unrolled
        constexpr int X_TOTAL = BN * 8;
        const size_t x_u_off = (size_t) u * 128;
#pragma unroll
        for (int idx = 0; idx < X_TOTAL; idx += THREADS) {
            const int i = idx + tid;
            if (i < X_TOTAL) {
                const int n   = i >> 3;
                const int k16 = i & 7;
                const int act_col = IS_ID ? smem_act_col[n] : (n < tile_n_valid ? (dense_n0 + n) : -1);
                const bool ok = (act_col >= 0);
                const uint4 * src = ok
                    ? (const uint4 *) (Xq + (size_t) act_col * K + x_u_off + (size_t) k16 * 16)
                    : (const uint4 *) Xq;
                rq4::cp_async16(&smem.x[st][n][k16 ^ (n & 7)], src, ok);
            }
        }
    };

    issue_stage(0, u_begin);
    rq4::cp_async_commit();

    int st = 0;
    for (int u = u_begin; u < u_end; ++u) {
        if (u + 1 < u_end) {
            issue_stage(st ^ 1, u + 1);
            rq4::cp_async_commit();
            rq4::cp_async_wait<1>();
        } else {
            rq4::cp_async_wait<0>();
        }
        __syncthreads();

        // Load packed ds headers (fp16 d_top + 4x4b sub-scales) for our MT slabs (rows group and group+8)
        uint32_t ds0[MT], ds1[MT];
        float dw0[MT], dw1[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            ds0[mt] = smem.w[st][ws0 + mt].ds[group + 0];
            ds1[mt] = smem.w[st][ws0 + mt].ds[group + 8];
            dw0[mt] = __half2float(__ushort_as_half((uint16_t) (ds0[mt] & 0xFFFFu)));
            dw1[mt] = __half2float(__ushort_as_half((uint16_t) (ds1[mt] & 0xFFFFu)));
        }

        auto load_dx_pair = [&](const float * xs_row, int col_local, float & dx0, float & dx1) {
            if constexpr (IS_ID) {
                const int ac0 = smem_act_col[col_local];
                const int ac1 = smem_act_col[col_local + 1];
                dx0 = (ac0 >= 0) ? __ldg(xs_row + ac0) : 0.0f;
                dx1 = (ac1 >= 0) ? __ldg(xs_row + ac1) : 0.0f;
            } else {
                if (col_local < tile_n_valid) {
                    const float2 s2 = __ldg((const float2 *) (xs_row + dense_n0 + col_local));
                    dx0 = s2.x;
                    dx1 = (col_local + 1 < tile_n_valid) ? s2.y : 0.0f;
                } else {
                    dx0 = 0.0f;
                    dx1 = 0.0f;
                }
            }
        };

        if constexpr (ACT_SPAN == 128) {
            // s32_strA128: load Xs ONCE per K=128 (zero global LDG inside j=0..3), stream per-j
            // mma_s8 with 0x4B400000 magic init (|dot_32| <= 516,128 << 2^22 -> exact 1-FADD i2f,
            // 0 XU I2FP, 0 spills), pipelining all MT IMMAs per np before FP32 rescale.
            const float * xs_u = Xs + (size_t) u * xs_stride;
            float dx0[NT], dx1[NT];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                load_dx_pair(xs_u, nb0 + nt * 8 + tid4 * 2, dx0[nt], dx1[nt]);
            }

#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const int sh = 16 + (j << 2);
                float s0[MT], s1[MT];
                uint32_t a_frag[MT][4];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    s0[mt] = dw0[mt] * ai8h_u4_p1_to_f32(ds0[mt] >> sh);
                    s1[mt] = dw1[mt] * ai8h_u4_p1_to_f32(ds1[mt] >> sh);
                    const void * wptr = &smem.w[st][ws0 + mt].q[2 * j + (lane >> 4)][lane & 15];
                    ai8h_ldmatrix_x4(a_frag[mt], wptr);
                }
#pragma unroll
                for (int np = 0; np < NT / 2; ++np) {
                    const int n_row = nb0 + np * 16 + ((lane >> 4) * 8) + (lane & 7);
                    const int k16_b = 2 * j + ((lane >> 3) & 1);
                    uint32_t b_frag[4];
                    ai8h_ldmatrix_x4(b_frag, &smem.x[st][n_row][k16_b ^ (n_row & 7)]);

                    int p0[MT][4], p1[MT][4];
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        p0[mt][0] = p0[mt][1] = p0[mt][2] = p0[mt][3] = 0x4B400000;
                        p1[mt][0] = p1[mt][1] = p1[mt][2] = p1[mt][3] = 0x4B400000;
                        rq4::mma_s8(p0[mt], a_frag[mt], b_frag[0], b_frag[1]);
                        rq4::mma_s8(p1[mt], a_frag[mt], b_frag[2], b_frag[3]);
                    }
                    const float x00 = dx0[2 * np + 0], x01 = dx1[2 * np + 0];
                    const float x10 = dx0[2 * np + 1], x11 = dx1[2 * np + 1];
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        const float f00 = __int_as_float(p0[mt][0]) - 12582912.0f;
                        const float f01 = __int_as_float(p0[mt][1]) - 12582912.0f;
                        const float f02 = __int_as_float(p0[mt][2]) - 12582912.0f;
                        const float f03 = __int_as_float(p0[mt][3]) - 12582912.0f;
                        c_acc[mt][2 * np + 0][0] = fmaf(f00, s0[mt] * x00, c_acc[mt][2 * np + 0][0]);
                        c_acc[mt][2 * np + 0][1] = fmaf(f01, s0[mt] * x01, c_acc[mt][2 * np + 0][1]);
                        c_acc[mt][2 * np + 0][2] = fmaf(f02, s1[mt] * x00, c_acc[mt][2 * np + 0][2]);
                        c_acc[mt][2 * np + 0][3] = fmaf(f03, s1[mt] * x01, c_acc[mt][2 * np + 0][3]);
                        const float f10 = __int_as_float(p1[mt][0]) - 12582912.0f;
                        const float f11 = __int_as_float(p1[mt][1]) - 12582912.0f;
                        const float f12 = __int_as_float(p1[mt][2]) - 12582912.0f;
                        const float f13 = __int_as_float(p1[mt][3]) - 12582912.0f;
                        c_acc[mt][2 * np + 1][0] = fmaf(f10, s0[mt] * x10, c_acc[mt][2 * np + 1][0]);
                        c_acc[mt][2 * np + 1][1] = fmaf(f11, s0[mt] * x11, c_acc[mt][2 * np + 1][1]);
                        c_acc[mt][2 * np + 1][2] = fmaf(f12, s1[mt] * x10, c_acc[mt][2 * np + 1][2]);
                        c_acc[mt][2 * np + 1][3] = fmaf(f13, s1[mt] * x11, c_acc[mt][2 * np + 1][3]);
                    }
                }
            }
        } else {
            // ACT_SPAN == 32 (optional A8_H_s32): stream np pairs with 0x4B400000 magic init -> 0 stack spills.
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const int sh = 16 + (j << 2);
                float s0[MT], s1[MT];
                uint32_t a_frag[MT][4];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    s0[mt] = dw0[mt] * ai8h_u4_p1_to_f32(ds0[mt] >> sh);
                    s1[mt] = dw1[mt] * ai8h_u4_p1_to_f32(ds1[mt] >> sh);
                    ai8h_ldmatrix_x4(a_frag[mt], &smem.w[st][ws0 + mt].q[2 * j + (lane >> 4)][lane & 15]);
                }
                const float * xs_j = Xs + (size_t) (u * 4 + j) * xs_stride;
#pragma unroll
                for (int np = 0; np < NT / 2; ++np) {
                    const int n_row = nb0 + np * 16 + ((lane >> 4) * 8) + (lane & 7);
                    const int k16_b = 2 * j + ((lane >> 3) & 1);
                    uint32_t b_frag[4];
                    ai8h_ldmatrix_x4(b_frag, &smem.x[st][n_row][k16_b ^ (n_row & 7)]);

                    const int c0 = nb0 + (2 * np + 0) * 8 + tid4 * 2;
                    const int c1 = nb0 + (2 * np + 1) * 8 + tid4 * 2;
                    float dx00, dx01, dx10, dx11;
                    load_dx_pair(xs_j, c0, dx00, dx01);
                    load_dx_pair(xs_j, c1, dx10, dx11);

                    int p0[MT][4], p1[MT][4];
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        p0[mt][0] = p0[mt][1] = p0[mt][2] = p0[mt][3] = 0x4B400000;
                        p1[mt][0] = p1[mt][1] = p1[mt][2] = p1[mt][3] = 0x4B400000;
                        rq4::mma_s8(p0[mt], a_frag[mt], b_frag[0], b_frag[1]);
                        rq4::mma_s8(p1[mt], a_frag[mt], b_frag[2], b_frag[3]);
                    }
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        const float f00 = __int_as_float(p0[mt][0]) - 12582912.0f;
                        const float f01 = __int_as_float(p0[mt][1]) - 12582912.0f;
                        const float f02 = __int_as_float(p0[mt][2]) - 12582912.0f;
                        const float f03 = __int_as_float(p0[mt][3]) - 12582912.0f;
                        c_acc[mt][2 * np + 0][0] = fmaf(f00, s0[mt] * dx00, c_acc[mt][2 * np + 0][0]);
                        c_acc[mt][2 * np + 0][1] = fmaf(f01, s0[mt] * dx01, c_acc[mt][2 * np + 0][1]);
                        c_acc[mt][2 * np + 0][2] = fmaf(f02, s1[mt] * dx00, c_acc[mt][2 * np + 0][2]);
                        c_acc[mt][2 * np + 0][3] = fmaf(f03, s1[mt] * dx01, c_acc[mt][2 * np + 0][3]);
                        const float f10 = __int_as_float(p1[mt][0]) - 12582912.0f;
                        const float f11 = __int_as_float(p1[mt][1]) - 12582912.0f;
                        const float f12 = __int_as_float(p1[mt][2]) - 12582912.0f;
                        const float f13 = __int_as_float(p1[mt][3]) - 12582912.0f;
                        c_acc[mt][2 * np + 1][0] = fmaf(f10, s0[mt] * dx10, c_acc[mt][2 * np + 1][0]);
                        c_acc[mt][2 * np + 1][1] = fmaf(f11, s0[mt] * dx11, c_acc[mt][2 * np + 1][1]);
                        c_acc[mt][2 * np + 1][2] = fmaf(f12, s1[mt] * dx10, c_acc[mt][2 * np + 1][2]);
                        c_acc[mt][2 * np + 1][3] = fmaf(f13, s1[mt] * dx11, c_acc[mt][2 * np + 1][3]);
                    }
                }
            }
        }

        __syncthreads();
        st ^= 1;
    }

    // Write C_acc [MT][NT][4] to Y_out
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int m0 = (g0 + ws0 + mt) * 16 + group;
        const int m1 = m0 + 8;
        const bool ok_m0 = m0 < M;
        const bool ok_m1 = m1 < M;
        if (!ok_m0 && !ok_m1) {
            continue;
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int c0 = nb0 + nt * 8 + tid4 * 2 + 0;
            const int c1 = c0 + 1;
            const int64_t y_off0 = IS_ID
                ? (c0 < tile_n_valid ? __ldg(&idmap.pair_y[id_off + c0]) : -1)
                : (c0 < tile_n_valid ? ((int64_t) (dense_n0 + c0) * M) : -1);
            const int64_t y_off1 = IS_ID
                ? (c1 < tile_n_valid ? __ldg(&idmap.pair_y[id_off + c1]) : -1)
                : (c1 < tile_n_valid ? ((int64_t) (dense_n0 + c1) * M) : -1);
            if (y_off0 >= 0) {
                if (ok_m0) Y_out[y_off0 + m0] = c_acc[mt][nt][0];
                if (ok_m1) Y_out[y_off0 + m1] = c_acc[mt][nt][2];
            }
            if (y_off1 >= 0) {
                if (ok_m0) Y_out[y_off1 + m0] = c_acc[mt][nt][1];
                if (ok_m1) Y_out[y_off1 + m1] = c_acc[mt][nt][3];
            }
        }
    }

    if constexpr (SEG == 2) {
        // [AI8H-KVF] in-kernel split-K reduce: the last of the seg_sk CTAs of this (member, tile_m) sums the slices for the
        // tile's rows in slice order 0..sk-1, element by element, exactly as k_ai8h_splitk_reduce does.
        if (seg_sk > 1) {
            __shared__ int s_last;
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                int * c = segs.ctr + segs.ctr0[seg] + tile_m;
                const int prev = atomicAdd(c, 1);
                s_last = prev == seg_sk - 1;
                if (s_last) {
                    atomicExch(c, 0); // every slice has arrived: ready for the next launch
                }
            }
            __syncthreads();
            if (s_last) {
                __threadfence();
                const size_t total = (size_t) N_tot * (size_t) M;
                const int r0 = g0 * 16;
                const int nr = min(BM, M - r0);
                float * out = segs.dst[seg];
                for (int z = tid; z < N_tot * nr; z += THREADS) {
                    const int n = z / nr;
                    const size_t off = (size_t) n * M + r0 + (z - n * nr);
                    float acc = __ldcg(Y + off);
                    for (int k = 1; k < seg_sk; ++k) {
                        acc += __ldcg(Y + (size_t) k * total + off);
                    }
                    out[off] = acc;
                }
            }
        }
    }
}

// [AI8H-KVF] split-K reduce for all members of a segmented launch in one kernel (SEG = 1): same per-element order as
// k_ai8h_splitk_reduce. Member s owns float4 indices [f0[s], f0[s+1]).
struct Ai8hSegRed {
    const float * part[AI8H_SEG_MAX];
    float *       dst[AI8H_SEG_MAX];
    int           sk[AI8H_SEG_MAX];
    int           tot4[AI8H_SEG_MAX];
    int           f0[AI8H_SEG_MAX + 1];
    int           n;
};

__global__ void k_ai8h_splitk_reduce_seg(Ai8hSegRed r) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= r.f0[r.n]) {
        return;
    }
    int s = 0;
    while (s + 1 < r.n && idx >= r.f0[s + 1]) {
        ++s;
    }
    idx -= r.f0[s];
    const float4 * src4 = (const float4 *) r.part[s];
    const int total_f4 = r.tot4[s];
    float4 acc = src4[idx];
    for (int k = 1; k < r.sk[s]; ++k) {
        const float4 v = src4[(size_t) k * total_f4 + idx];
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
    }
    ((float4 *) r.dst[s])[idx] = acc;
}

template <int BM, int BN, int WARP_M, int WARP_N, int ACT_SPAN, bool IS_ID, int MIN_CTAS>
static void dispatch_coop_tile(
        const void *   w_base,
        const int8_t * Xq,
        const float *  Xs,
        float *        Y,
        int M,
        int K,
        int N_tot,
        int xs_stride,
        int64_t w_exp_stride_bytes,
        Ai8hIdMap idmap,
        dim3 grid,
        cudaStream_t stream) {
    constexpr int W_SLABS = BM / 16;
    constexpr size_t SMEM_BYTES = 2 * ((size_t) W_SLABS * sizeof(Ai8hSmemUnit) + (size_t) BN * 128);
    auto * fn = k_ai8h_coop<BM, BN, WARP_M, WARP_N, ACT_SPAN, IS_ID, MIN_CTAS>;
    static std::atomic<uint32_t> smem_configured_mask{0};
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    const uint32_t bit = 1u << (dev & 31);
    if ((smem_configured_mask.load(std::memory_order_acquire) & bit) == 0u) {
        // Request 100 KiB SMEM carveout on SM 8.6 so 49 KiB tiles (128x64, 64x128) run 2 CTAs/SM
        // and 16-25 KiB tiles (32x32, 64x32, 64x16) run 3-5 CTAs/SM.
        CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        if constexpr (SMEM_BYTES > 48 * 1024) {
            CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) SMEM_BYTES));
        }
        smem_configured_mask.fetch_or(bit, std::memory_order_release);
    }
    fn<<<grid, 32 * WARP_M * WARP_N, SMEM_BYTES, stream>>>(
        w_base, Xq, Xs, Y, M, K, N_tot, xs_stride, w_exp_stride_bytes, idmap, Ai8hSegs{});
}

enum TileKind { TILE_32x16, TILE_32x32, TILE_64x16, TILE_64x32, TILE_64x64, TILE_128x64, TILE_64x128, TILE_128x128 };

static inline void tile_dims(TileKind kind, int & bm, int & bn, int & warps) {
    switch (kind) {
        case TILE_32x16:   bm =  32; bn =  16; warps = 2; return;
        case TILE_32x32:   bm =  32; bn =  32; warps = 4; return;
        case TILE_64x16:   bm =  64; bn =  16; warps = 4; return;
        case TILE_64x32:   bm =  64; bn =  32; warps = 4; return;
        case TILE_64x64:   bm =  64; bn =  64; warps = 4; return;
        case TILE_128x64:  bm = 128; bn =  64; warps = 8; return;
        case TILE_64x128:  bm =  64; bn = 128; warps = 8; return;
        case TILE_128x128: bm = 128; bn = 128; warps = 8; return;
    }
    bm = 128; bn = 64; warps = 8;
}

static inline TileKind select_tile_dense(int M, int K, int N_eff, int nsm) {
    switch (env_tile_override()) {
        case 1: return TILE_128x64;
        case 2: return TILE_64x128;
        case 3: return TILE_128x128;
        case 4: return TILE_64x32;
        case 5: return TILE_64x16;
        case 6: return TILE_32x32;
        case 7: return TILE_32x16;
        case 8: return TILE_64x64;
        default: break;
    }
    // Multi-user MTP / DSpine / DFlash width-aware tiling across N = 2..2048:
    // - Avoid wasting BN=128 lanes at N=2..64
    // - Avoid 2x HBM weight re-reads whenever weight matrix exceeds L2 (~6 MiB on SM 8.6):
    //   * N=33..64: M>=4096 -> TILE_128x64, M<4096 & M*K>=8M -> TILE_64x64 (1x W read + 3 CTAs/SM), else TILE_64x32
    //   * N=65..128: L2-resident W at N<=80 -> TILE_64x32, else TILE_64x128 (1x W read)
    const bool large_w = ((int64_t) M * (int64_t) K) >= (int64_t) (8 * 1024 * 1024);
    if (N_eff <= 16) return TILE_32x16;
    if (N_eff <= 32) return TILE_32x32;
    if (N_eff <= 64) {
        if (M >= 4096) return TILE_128x64;
        return large_w ? TILE_64x64 : TILE_64x32;
    }
    if (N_eff <= 128) {
        if (N_eff <= 80 && M < 4096 && !large_w) {
            return TILE_64x32;
        }
        return TILE_64x128;
    }
    const int ctas_128x64 = ((M + 127) / 128) * ((N_eff + 63) / 64);
    if (M >= 256 && ctas_128x64 >= nsm) {
        return TILE_128x64;
    }
    return TILE_64x128;
}

template <int ACT_SPAN, bool IS_ID>
static void dispatch_tile_by_kind(
        TileKind kind,
        const void *   w_base,
        const int8_t * Xq,
        const float *  Xs,
        float *        Y,
        int M,
        int K,
        int N_tot,
        int xs_stride,
        int max_y_grid,
        int split_k,
        int64_t w_exp_stride_bytes,
        Ai8hIdMap idmap,
        cudaStream_t stream) {
    const auto grid_for = [&](int bm, int bn) -> dim3 {
        return dim3((M + bm - 1) / bm, IS_ID ? max_y_grid : ((N_tot + bn - 1) / bn), IS_ID ? 1 : split_k);
    };
    switch (kind) {
        case TILE_32x16:
            dispatch_coop_tile<32, 16, 2, 1, ACT_SPAN, IS_ID, 4>(
                w_base, Xq, Xs, Y, M, K, N_tot, xs_stride, w_exp_stride_bytes, idmap, grid_for(32, 16), stream);
            break;
        case TILE_32x32:
            dispatch_coop_tile<32, 32, 2, 2, ACT_SPAN, IS_ID, 4>(
                w_base, Xq, Xs, Y, M, K, N_tot, xs_stride, w_exp_stride_bytes, idmap, grid_for(32, 32), stream);
            break;
        case TILE_64x16:
            dispatch_coop_tile<64, 16, 4, 1, ACT_SPAN, IS_ID, 4>(
                w_base, Xq, Xs, Y, M, K, N_tot, xs_stride, w_exp_stride_bytes, idmap, grid_for(64, 16), stream);
            break;
        case TILE_64x32:
            dispatch_coop_tile<64, 32, 2, 2, ACT_SPAN, IS_ID, 3>(
                w_base, Xq, Xs, Y, M, K, N_tot, xs_stride, w_exp_stride_bytes, idmap, grid_for(64, 32), stream);
            break;
        case TILE_64x64:
            dispatch_coop_tile<64, 64, 2, 2, ACT_SPAN, IS_ID, 3>(
                w_base, Xq, Xs, Y, M, K, N_tot, xs_stride, w_exp_stride_bytes, idmap, grid_for(64, 64), stream);
            break;
        case TILE_128x64:
            dispatch_coop_tile<128, 64, 4, 2, ACT_SPAN, IS_ID, 2>(
                w_base, Xq, Xs, Y, M, K, N_tot, xs_stride, w_exp_stride_bytes, idmap, grid_for(128, 64), stream);
            break;
        case TILE_64x128:
            dispatch_coop_tile<64, 128, 2, 4, ACT_SPAN, IS_ID, 2>(
                w_base, Xq, Xs, Y, M, K, N_tot, xs_stride, w_exp_stride_bytes, idmap, grid_for(64, 128), stream);
            break;
        case TILE_128x128:
            dispatch_coop_tile<128, 128, 4, 2, ACT_SPAN, IS_ID, 1>(
                w_base, Xq, Xs, Y, M, K, N_tot, xs_stride, w_exp_stride_bytes, idmap, grid_for(128, 128), stream);
            break;
    }
}

// split-K slices of the dense launch (ggml_cuda_ai8_coop128_mul_mat; the [AI8H-KVF] segmented launch uses the same count
// per member so its partial sums are the single launch's)
static int ai8h_dense_split_k(int M, int K, int N, int bm, int bn, int warps, int nsm) {
    const int n_units = K >> 7;
    const int base_ctas  = ((M + bm - 1) / bm) * ((N + bn - 1) / bn);
    const int base_warps = base_ctas * warps;
    int split_k = 1;
    const int sk_ov = env_splitk_override();
    if (sk_ov > 0) {
        split_k = std::min(sk_ov, std::max(1, n_units));
    } else if (N <= 128 && n_units >= 8 && base_warps < nsm * 12) {
        const int target_warps = nsm * 12;
        split_k = (target_warps + base_warps - 1) / base_warps;
        const int wide = env_splitk_wide_cap();
        split_k = wide > 4 ? std::min(split_k, std::min(wide, std::max(1, n_units / env_splitk_min_units())))
                           : std::min(split_k, std::min(4, std::max(1, n_units / 4)));
        if (split_k < 1) split_k = 1;
    }
    if (split_k > n_units) {
        split_k = std::max(1, n_units);
    }
    return split_k;
}

} // namespace

bool ggml_cuda_ai8_coop128_enabled(void) {
    return env_flag_on("GGML_CUDA_AI8H_COOP128", true);
}

bool ggml_cuda_ai8_coop128_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    if (!ggml_cuda_ai8_coop128_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    const int M = (int) src0->ne[1];
    const int K = (int) src0->ne[0];
    const int N = (int) (src1->ne[1] * src1->ne[2] * src1->ne[3]);
    if (K <= 0 || (K % 128) != 0 || M <= 0 || (M % 16) != 0 || N <= 0) {
        return false;
    }

    const int act_span = env_flag_on("GGML_CUDA_AI8H_ACT128", true) ? 128 : 32;
    const int n_scales_row = K / act_span;
    const int N_pad = (N + 127) & ~127; // safe upper pad across all BN
    const int xs_stride = (N + 3) & ~3; // 16-byte aligned rows for coalesced LDG.64

    // GGML_CUDA_AI8H_ACT_SHARE=1: attn_k and attn_v read one src1, the second reader skips the rot-quant launch
    int8_t * xq_ptr = nullptr;
    float  * xs_ptr = nullptr;
    bool     shared_hit = false;
    if (N <= 64) {
        const size_t xs_off = GGML_PAD((size_t) N_pad * K, 256);
        char * sh = ggml_cuda_ai8h_act_share(ctx, src1, K, N, xs_off + (size_t) n_scales_row * xs_stride * sizeof(float),
                                             shared_hit, act_span);
        if (sh != nullptr) {
            xq_ptr = (int8_t *) sh;
            xs_ptr = (float *) (sh + xs_off);
        }
    }
    ggml_cuda_pool_alloc<int8_t> xq_buf;
    ggml_cuda_pool_alloc<float>  xs_buf;
    if (xq_ptr == nullptr) {
        xq_ptr = xq_buf.alloc(ctx.pool(), (size_t) N_pad * K);
        xs_ptr = xs_buf.alloc(ctx.pool(), (size_t) n_scales_row * xs_stride);
    }

    cudaStream_t stream = ctx.stream();
    const int64_t s11 = src1->nb[1] / (int64_t) sizeof(float);
    const int64_t s12 = src1->nb[2] / (int64_t) sizeof(float);
    const int64_t s13 = src1->nb[3] / (int64_t) sizeof(float);

    if (!shared_hit) {
        launch_rot_quant_act(
            (const float *) src1->data, xq_ptr, xs_ptr,
            K, (int) src1->ne[1], (int) src1->ne[2], N, xs_stride, s11, s12, s13, act_span, stream);
    }

    if (act_span == 128 && ggml_cuda_ai8h_igemm_try(ctx.device, src0->data, xq_ptr, xs_ptr, (float *) dst->data, M, N, K, xs_stride, stream)) {
        g_ai8h_coop_fire[0].fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
    const TileKind tile = select_tile_dense(M, K, N, nsm);
    int bm = 0, bn = 0, warps = 0;
    tile_dims(tile, bm, bn, warps);

    const int split_k = ai8h_dense_split_k(M, K, N, bm, bn, warps, nsm);

    ggml_cuda_pool_alloc<float> y_part;
    float * y_target = (float *) dst->data;
    if (split_k > 1) {
        y_part.alloc(ctx.pool(), (size_t) split_k * (size_t) N * M);
        y_target = y_part.get();
    }

    Ai8hIdMap dummy_id = {};
    if (act_span == 128) {
        dispatch_tile_by_kind<128, false>(
            tile, src0->data, xq_ptr, xs_ptr, y_target,
            M, K, N, xs_stride, 1, split_k, 0, dummy_id, stream);
    } else {
        dispatch_tile_by_kind<32, false>(
            tile, src0->data, xq_ptr, xs_ptr, y_target,
            M, K, N, xs_stride, 1, split_k, 0, dummy_id, stream);
    }

    if (split_k > 1) {
        const int total_f4 = (int) (((size_t) N * M) >> 2); // M % 16 == 0 -> exact multiple of 4
        k_ai8h_splitk_reduce<<<(total_f4 + 255) / 256, 256, 0, stream>>>(
            y_part.get(), (float *) dst->data, total_f4, split_k);
    }

    g_ai8h_coop_fire[0].fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool ggml_cuda_ai8_coop128_mul_mat_id(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst) {
    if (!ggml_cuda_ai8_coop128_enabled()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }

    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    const int K     = (int) src0->ne[0];
    const int M     = (int) src0->ne[1];
    const int n_exp = (int) src0->ne[2];
    const int n_ids = (int) ids->ne[0];
    const int n_tok = (int) ids->ne[1];
    const int ne11  = (int) src1->ne[1];
    if (K <= 0 || (K % 128) != 0 || M <= 0 || (M % 16) != 0 || n_ids <= 0 || n_tok <= 0 || n_exp <= 0 || n_exp > 4096) {
        return false;
    }

    const int n_routes = n_ids * n_tok;
    const int act_cols = ne11 * n_tok;
    const int act_span = env_flag_on("GGML_CUDA_AI8H_ACT128", true) ? 128 : 32;
    const int n_scales_row = K / act_span;
    const int xs_stride = (act_cols + 3) & ~3;

    const int avg_per_exp = std::max(1, n_routes / std::max(1, n_exp));
    TileKind tile;
    switch (env_tile_override()) {
        case 1: tile = TILE_128x64;  break;
        case 2: tile = TILE_64x128;  break;
        case 3: tile = TILE_128x128; break;
        case 4: tile = TILE_64x32;   break;
        case 5: tile = TILE_64x16;   break;
        case 6: tile = TILE_32x32;   break;
        case 7: tile = TILE_32x16;   break;
        case 8: tile = TILE_64x64;   break;
        default:
            tile = (avg_per_exp <= 16) ? TILE_64x16 :
                   (avg_per_exp <= 32) ? TILE_64x32 : TILE_128x64;
            break;
    }
    int bm = 0, bn = 0, warps = 0;
    tile_dims(tile, bm, bn, warps);
    const int max_tiles = std::min(n_routes, n_exp + 1 + n_routes / bn);

    ggml_cuda_pool_alloc<int8_t> xq_buf(ctx.pool(), (size_t) act_cols * K);
    ggml_cuda_pool_alloc<float>  xs_buf(ctx.pool(), (size_t) n_scales_row * xs_stride);
    ggml_cuda_pool_alloc<int>    id_buf(ctx.pool(), ai8h_idmap_ints(max_tiles, n_routes));

    Ai8hIdMap idmap;
    int * p = id_buf.get();
    idmap.hdr      = p; p += 2;
    idmap.tile_exp = p; p += max_tiles;
    idmap.tile_off = p; p += max_tiles;
    idmap.tile_cnt = p; p += max_tiles;
    idmap.pair_act = p; p += n_routes;
    // Align pair_y to 8 bytes
    uintptr_t p_addr = (uintptr_t) p;
    p_addr = (p_addr + 7u) & ~((uintptr_t) 7u);
    idmap.pair_y   = (int64_t *) p_addr;

    cudaStream_t stream = ctx.stream();
    const int64_t s11 = src1->nb[1] / (int64_t) sizeof(float);
    const int64_t s12 = src1->nb[2] / (int64_t) sizeof(float);
    const int64_t s13 = src1->nb[3] / (int64_t) sizeof(float);

    launch_rot_quant_act(
        (const float *) src1->data, xq_buf.get(), xs_buf.get(),
        K, ne11, n_tok, act_cols, xs_stride, s11, s12, s13, act_span, stream);

    const int64_t y_nb1_f32 = (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t y_nb2_f32 = (int64_t) (dst->nb[2] / sizeof(float));
    const size_t id_smem = (size_t) (2 * (n_exp + 1)) * sizeof(int);
    k_ai8h_ids_helper<<<1, 256, id_smem, stream>>>(
        (const char *) ids->data, ids->nb[0], ids->nb[1],
        n_ids, n_tok, ne11, n_exp, bn, y_nb1_f32, y_nb2_f32, idmap);

    if (act_span == 128) {
        dispatch_tile_by_kind<128, true>(
            tile, src0->data, xq_buf.get(), xs_buf.get(), (float *) dst->data,
            M, K, act_cols, xs_stride, max_tiles, 1, (int64_t) src0->nb[2], idmap, stream);
    } else {
        dispatch_tile_by_kind<32, true>(
            tile, src0->data, xq_buf.get(), xs_buf.get(), (float *) dst->data,
            M, K, act_cols, xs_stride, max_tiles, 1, (int64_t) src0->nb[2], idmap, stream);
    }

    g_ai8h_coop_fire[1].fetch_add(1, std::memory_order_relaxed);
    return true;
}

uint64_t ggml_cuda_ai8_coop128_fire_count(int which) {
    if (which < 0 || which >= 2) return 0;
    return g_ai8h_coop_fire[which].load(std::memory_order_relaxed);
}

void ggml_cuda_ai8_coop128_reset_fire_count(void) {
    g_ai8h_coop_fire[0].store(0, std::memory_order_relaxed);
    g_ai8h_coop_fire[1].store(0, std::memory_order_relaxed);
}

// [M5-RES] AI8H verify group (2..8 tokens sharing one activation quantize), off by default: GGML_CUDA_M5_AI8H_VGROUP=1
#include "m5-ai8h-vgroup.inc"
