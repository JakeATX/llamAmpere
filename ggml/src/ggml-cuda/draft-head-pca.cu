#include "draft-head-pca.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#ifndef GGML_COMMON_DECL
#define GGML_COMMON_DECL_CUDA
#include "../ggml-common.h"
#undef GGML_COMMON_DECL_CUDA
#endif

#include <atomic>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstring>

static_assert(QK_K == 256, "super-blocks of 256 weights");
static_assert(sizeof(block_q4_K) == 144 && offsetof(block_q4_K, scales) == 4 && offsetof(block_q4_K, qs) == 16, "Q4_K layout");
static_assert(sizeof(block_q6_K) == 210 && offsetof(block_q6_K, qh) == 128 && offsetof(block_q6_K, scales) == 192 && offsetof(block_q6_K, d) == 208, "Q6_K layout");
static_assert(sizeof(block_q8_0) == 34 && offsetof(block_q8_0, qs) == 2, "Q8_0 layout");
static_assert(sizeof(block_q4_0) == 18 && offsetof(block_q4_0, qs) == 2, "Q4_0 layout");

static constexpr int PCA_GROUP      = 64;  // tokens per entry of gmax
static constexpr int PCA_SCORE_ROWS = 128; // vocabulary rows per block of stage 1b
static constexpr int PCA_MAX_PICK   = DRAFT_HEAD_PCA_MAX_PICK;
static constexpr int PCA_MAX_GROUPS = DRAFT_HEAD_PCA_MAX_VOCAB/PCA_GROUP;

static __device__ __forceinline__ float pca_half(const uint16_t v) {
    return __half2float(*reinterpret_cast<const half *>(&v));
}

static __device__ __forceinline__ int pca_dp4a(const uint32_t a, const uint32_t b, const int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a((int) a, (int) b, c);
#else
    int r = c;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        r += (int) (int8_t) (a >> (8*i)) * (int) (int8_t) (b >> (8*i));
    }
    return r;
#endif
}

// NaN and +-Inf scores rank below every finite score
static __device__ __forceinline__ float pca_finite(const float v) {
    return fabsf(v) <= FLT_MAX ? v : -FLT_MAX;
}

// sums four values over groups of 4 lanes with 3 shuffles instead of 8: lane l gets the sum of a[l & 3]
static __device__ __forceinline__ float pca_fold4(const float a0, const float a1, const float a2, const float a3, const int lane) {
    const bool b0 = lane & 1;
    const bool b1 = lane & 2;
    const float s01 = (b0 ? a1 : a0) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? a0 : a1, 1);
    const float s23 = (b0 ? a3 : a2) + __shfl_xor_sync(0xFFFFFFFFu, b0 ? a2 : a3, 1);
    return (b1 ? s23 : s01) + __shfl_xor_sync(0xFFFFFFFFu, b1 ? s01 : s23, 2);
}

// ---------------------------------------------------------------------------------------------------------------------
// stage 1a: projection on the basis
// ---------------------------------------------------------------------------------------------------------------------

// one warp per 256 columns and 32 basis rows, so the basis is streamed by all SMs; a lane keeps its 8 columns of x in registers
template <int T>
static __global__ void __launch_bounds__(32) k_pca_project(
        const float * __restrict__ x, const uint16_t * __restrict__ basis, const int width, const int rank, float * __restrict__ part) {
    const int lane = threadIdx.x;
    const int kc   = blockIdx.x;
    const int r0   = blockIdx.y*32;
    const int col  = kc*256 + lane*8;

    float4 xv[T][2];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float4 * xp = (const float4 *) (x + (size_t) t*width + col);
        xv[t][0] = xp[0];
        xv[t][1] = xp[1];
    }

#pragma unroll 1
    for (int r = r0; r < r0 + 32; r += 4) {
        uint4 w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            w[i] = *(const uint4 *) (basis + (size_t) (r + i)*width + col);
        }
        float2 p[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            p[i][0] = make_float2(pca_half(w[i].x & 0xFFFF), pca_half(w[i].x >> 16));
            p[i][1] = make_float2(pca_half(w[i].y & 0xFFFF), pca_half(w[i].y >> 16));
            p[i][2] = make_float2(pca_half(w[i].z & 0xFFFF), pca_half(w[i].z >> 16));
            p[i][3] = make_float2(pca_half(w[i].w & 0xFFFF), pca_half(w[i].w >> 16));
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float a[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                a[i] = p[i][0].x*xv[t][0].x + p[i][0].y*xv[t][0].y + p[i][1].x*xv[t][0].z + p[i][1].y*xv[t][0].w +
                       p[i][2].x*xv[t][1].x + p[i][2].y*xv[t][1].y + p[i][3].x*xv[t][1].z + p[i][3].y*xv[t][1].w;
            }
            float s = pca_fold4(a[0], a[1], a[2], a[3], lane);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 16);
            if (lane < 4) {
                part[((size_t) t*(width/256) + kc)*rank + r + lane] = s;
            }
        }
    }
}

// one warp per Q8_0 block of 32 coordinates
static __global__ void __launch_bounds__(32) k_pca_quantize(
        const float * __restrict__ part, const int n_part, const int rank,
        int8_t * __restrict__ low_q, float * __restrict__ low_d, int * __restrict__ low_s) {
    const int lane = threadIdx.x;
    const int b    = blockIdx.x;
    const int t    = blockIdx.y;
    const int r    = b*32 + lane;

    const float * p = part + (size_t) t*n_part*rank + r;
    float v = 0.0f;
#pragma unroll 4
    for (int k = 0; k < n_part; ++k) {
        v += p[(size_t) k*rank];
    }

    // an Inf or NaN coordinate must reach the scores (fmaxf drops NaN), the pick then ignores the whole row
    float amax = fabsf(v) <= FLT_MAX ? fabsf(v) : INFINITY;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    }
    const bool  ok = amax <= FLT_MAX;
    const float d  = amax*(1.0f/127.0f);
    const float id = ok && d > 0.0f ? 1.0f/d : 0.0f;
    const int   q  = ok ? max(-127, min(127, __float2int_rn(v*id))) : 0;

    int sum = q;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, o);
    }

    low_q[(size_t) t*rank + r] = (int8_t) q;
    if (lane == 0) {
        low_d[t*(rank/32) + b] = ok ? d : NAN;
        low_s[t*(rank/32) + b] = sum;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// stage 1b: scores of the whole vocabulary in the basis
// ---------------------------------------------------------------------------------------------------------------------

// One warp per 256 coordinates. A lane owns one block of 32 coordinates, so its part of all T rows of x stays in registers and
// the screen is read once: 8 lanes make a row, a warp has 4 row groups with 4 rows in flight each. The warps meet once per
// block, behind the last row. The same pass leaves the best score of every group of 64 tokens for the pick.
template <int T, bool Q4>
static __global__ void __launch_bounds__(DRAFT_HEAD_PCA_MAX_RANK/8) k_pca_score(
        const uint4 * __restrict__ codes, const uint16_t * __restrict__ scales,
        const int8_t * __restrict__ low_q, const float * __restrict__ low_d, const int * __restrict__ low_s,
        const int rank, const int n_vocab, const int stride, float * __restrict__ z, float * __restrict__ gmax) {
    constexpr int NC = Q4 ? 1 : 2;

    __shared__ __align__(16) float s_part[DRAFT_HEAD_PCA_MAX_RANK/256][T][PCA_SCORE_ROWS];

    const int lane  = threadIdx.x & 31;
    const int seg   = threadIdx.x >> 5;
    const int n_seg = rank >> 8;
    const int n_blk = rank >> 5;
    const int b     = seg*8 + (lane & 7);
    const int v0    = blockIdx.x*PCA_SCORE_ROWS;

    uint4 xq[T][2];
    float xd[T];
    int   xs[T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const uint4 * p = (const uint4 *) (low_q + (size_t) t*rank + b*32);
        xq[t][0] = p[0];
        xq[t][1] = p[1];
        xd[t]    = low_d[t*n_blk + b];
        xs[t]    = Q4 ? -8*low_s[t*n_blk + b] : 0;
    }

#pragma unroll 1
    for (int i0 = (lane >> 3)*4; i0 < PCA_SCORE_ROWS; i0 += 16) {
        uint4 c[4][NC];
        float d[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const size_t  v = min(v0 + i0 + j, n_vocab - 1);
            const uint4 * p = codes + (v*n_blk + b)*NC;
#pragma unroll
            for (int k = 0; k < NC; ++k) {
                c[j][k] = p[k];
            }
            d[j] = pca_half(scales[v*n_blk + b]);
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float a[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int dot = xs[t];
                if (Q4) {
                    // Q4_0: byte i holds weight i in the low and weight i + 16 in the high nibble, both biased by 8
                    const uint4 w = c[j][0];
                    dot = pca_dp4a( w.x       & 0x0F0F0F0Fu, xq[t][0].x, dot);
                    dot = pca_dp4a( w.y       & 0x0F0F0F0Fu, xq[t][0].y, dot);
                    dot = pca_dp4a( w.z       & 0x0F0F0F0Fu, xq[t][0].z, dot);
                    dot = pca_dp4a( w.w       & 0x0F0F0F0Fu, xq[t][0].w, dot);
                    dot = pca_dp4a((w.x >> 4) & 0x0F0F0F0Fu, xq[t][1].x, dot);
                    dot = pca_dp4a((w.y >> 4) & 0x0F0F0F0Fu, xq[t][1].y, dot);
                    dot = pca_dp4a((w.z >> 4) & 0x0F0F0F0Fu, xq[t][1].z, dot);
                    dot = pca_dp4a((w.w >> 4) & 0x0F0F0F0Fu, xq[t][1].w, dot);
                } else {
#pragma unroll
                    for (int k = 0; k < NC; ++k) {
                        dot = pca_dp4a(c[j][k].x, xq[t][k].x, dot);
                        dot = pca_dp4a(c[j][k].y, xq[t][k].y, dot);
                        dot = pca_dp4a(c[j][k].z, xq[t][k].z, dot);
                        dot = pca_dp4a(c[j][k].w, xq[t][k].w, dot);
                    }
                }
                a[j] = (float) dot*(d[j]*xd[t]);
            }
            float s = pca_fold4(a[0], a[1], a[2], a[3], lane);
            s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
            if ((lane & 4) == 0) {
                s_part[seg][t][i0 + (lane & 3)] = s;
            }
        }
    }
    __syncthreads();

    const int i = lane*4;
#pragma unroll 1
    for (int t = seg; t < T; t += n_seg) {
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll 1
        for (int k = 0; k < n_seg; ++k) {
            const float4 p = *(const float4 *) &s_part[k][t][i];
            s.x += p.x;
            s.y += p.y;
            s.z += p.z;
            s.w += p.w;
        }
        s.x = v0 + i + 0 < n_vocab ? pca_finite(s.x) : -FLT_MAX;
        s.y = v0 + i + 1 < n_vocab ? pca_finite(s.y) : -FLT_MAX;
        s.z = v0 + i + 2 < n_vocab ? pca_finite(s.z) : -FLT_MAX;
        s.w = v0 + i + 3 < n_vocab ? pca_finite(s.w) : -FLT_MAX;
        *(float4 *) (z + (size_t) t*stride + v0 + i) = s;

        float m = fmaxf(fmaxf(s.x, s.y), fmaxf(s.z, s.w));
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, o));
        }
        if ((lane & 15) == 0) {
            gmax[(size_t) t*(stride/PCA_GROUP) + v0/PCA_GROUP + (lane >> 4)] = m;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// stage 1c: candidate pick
// ---------------------------------------------------------------------------------------------------------------------

static constexpr int      PCA_PICK_BLOCK = 512;
static constexpr int      PCA_PICK_WARPS = PCA_PICK_BLOCK/32;
static constexpr int      PCA_BINS       = 256;
static constexpr int      PCA_KEEP       = 2048;
static constexpr int      PCA_DIST_BITS  = 24;
static constexpr uint32_t PCA_DIST_NONE  = 0xFFFFFFFFu;

struct pca_cross {
    int bin;  // first bin at which `want` entries are counted, -1 if there are fewer
    int excl; // entries in the bins before it
    int incl; // entries up to and including it
};

// exclusive prefix sum over the block in thread order; s_warp must not be in use
static __device__ __forceinline__ int pca_block_scan(const int v, int * s_warp, int & total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    int c = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xFFFFFFFFu, c, o);
        c += lane >= o ? u : 0;
    }
    if (lane == 31) {
        s_warp[warp] = c;
    }
    __syncthreads();
    total = 0;
#pragma unroll
    for (int i = 0; i < PCA_PICK_WARPS; ++i) {
        c     += i < warp ? s_warp[i] : 0;
        total += s_warp[i];
    }
    __syncthreads();
    return c - v;
}

// every bin has a thread, so the bin where the count crosses `want` is found without walking the bins
static __device__ __forceinline__ pca_cross pca_find_cross(const int * s_bin, const int want, int * s_warp, pca_cross * s_cross) {
    const int tid = threadIdx.x;
    const int n   = tid < PCA_BINS ? s_bin[tid] : 0;
    if (tid == 0) {
        s_cross->bin = -1;
    }
    int total;
    const int excl = pca_block_scan(n, s_warp, total);
    if (excl < want && excl + n >= want) {
        s_cross->bin  = tid;
        s_cross->excl = excl;
        s_cross->incl = excl + n;
    }
    __syncthreads();
    const pca_cross res = *s_cross;
    __syncthreads();
    return res;
}

static __device__ __forceinline__ float pca_block_max(float v, float * s_warp) {
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, o));
    }
    if ((threadIdx.x & 31) == 0) {
        s_warp[threadIdx.x >> 5] = v;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < PCA_PICK_WARPS; ++i) {
        v = fmaxf(v, s_warp[i]);
    }
    __syncthreads();
    return v;
}

// fixed-point distance to the best score, 0 .. 2^24 - 1
static __device__ __forceinline__ uint32_t pca_dist(const float v, const float top, const float scale) {
    return v == -FLT_MAX ? PCA_DIST_NONE : (uint32_t) fminf((top - v)*scale, (float) ((1 << PCA_DIST_BITS) - 1));
}

static __device__ __forceinline__ float pca_dist_scale(const float top, const float low) {
    const float range = fminf(top - low, FLT_MAX);
    return range > 0.0f ? fminf((float) ((1 << PCA_DIST_BITS) - 1)/range, FLT_MAX) : 0.0f;
}

// One block per row. A 256-bin histogram of the group maxima bounds the distance within which `want` groups, and so at least
// `want` tokens, have a score. A second one over the tokens of those groups finds the cut. It is refined inside the crossing
// bin while that bin would overflow the list; what is left then are exact ties, of which the lowest ids are taken.
// The result is a set that depends on the scores only, with min(want, finite scores) .. PCA_MAX_PICK tokens.
static __global__ void __launch_bounds__(PCA_PICK_BLOCK) k_pca_pick(
        const float * __restrict__ z, const float * __restrict__ gmax, const int n_vocab, const int stride, const int want,
        int32_t * __restrict__ cand, int32_t * __restrict__ cnt) {
    __shared__ float     s_gmax[PCA_MAX_GROUPS];
    __shared__ uint16_t  s_near[PCA_MAX_GROUPS];
    __shared__ uint32_t  s_keep_d[PCA_KEEP];
    __shared__ int32_t   s_keep_i[PCA_KEEP];
    __shared__ int       s_bin[PCA_BINS];
    __shared__ int       s_warp_i[PCA_PICK_WARPS];
    __shared__ float     s_warp_f[PCA_PICK_WARPS];
    __shared__ pca_cross s_cross;
    __shared__ int       s_n_near;
    __shared__ int       s_n_keep;
    __shared__ int       s_n_out;

    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    const int ng  = (n_vocab + PCA_GROUP - 1)/PCA_GROUP;

    z    += (size_t) row*stride;
    gmax += (size_t) row*(stride/PCA_GROUP);
    cand += (size_t) row*PCA_MAX_PICK;

    float top     = -FLT_MAX;
    float neg_low = -FLT_MAX;
    int   n_valid = 0;
#pragma unroll 4
    for (int g = tid; g < ng; g += PCA_PICK_BLOCK) {
        const float v = gmax[g];
        s_gmax[g] = v;
        if (v != -FLT_MAX) {
            top     = fmaxf(top, v);
            neg_low = fmaxf(neg_low, -v);
            n_valid++;
        }
    }
    if (tid < PCA_BINS) {
        s_bin[tid] = 0;
    }
    if (tid == 0) {
        s_n_near = 0;
        s_n_keep = 0;
        s_n_out  = 0;
    }
    top     = pca_block_max(top,     s_warp_f);
    neg_low = pca_block_max(neg_low, s_warp_f);
    int n_valid_all;
    pca_block_scan(n_valid, s_warp_i, n_valid_all);
    if (n_valid_all == 0) {
        if (tid == 0) {
            cnt[row] = 0;
        }
        return;
    }

    float    scale = pca_dist_scale(top, -neg_low);
    uint32_t limit = 1u << PCA_DIST_BITS;
    bool     whole = n_valid_all < want || !(top > -neg_low);
    if (!whole) {
#pragma unroll 1
        for (int g = tid; g < ng; g += PCA_PICK_BLOCK) {
            const uint32_t d = pca_dist(s_gmax[g], top, scale);
            if (d != PCA_DIST_NONE) {
                atomicAdd(&s_bin[d >> (PCA_DIST_BITS - 8)], 1);
            }
        }
        __syncthreads();
        const pca_cross c = pca_find_cross(s_bin, want, s_warp_i, &s_cross);
        limit = (uint32_t) (c.bin + 1) << (PCA_DIST_BITS - 8);
        whole = c.bin == PCA_BINS - 1;
        if (tid < PCA_BINS) {
            s_bin[tid] = 0;
        }
        __syncthreads();
    }
    if (whole) {
        // the group maxima do not bound the cut: measure the distance down to the lowest score of the row
        float nl = -FLT_MAX;
#pragma unroll 1
        for (int e = tid; e < ng*PCA_GROUP; e += PCA_PICK_BLOCK) {
            const float v = z[e];
            nl = v != -FLT_MAX ? fmaxf(nl, -v) : nl;
        }
        scale = pca_dist_scale(top, -pca_block_max(nl, s_warp_f));
        limit = 1u << PCA_DIST_BITS;
    }

#pragma unroll 1
    for (int g = tid; g < ng; g += PCA_PICK_BLOCK) {
        const float v = s_gmax[g];
        if (v != -FLT_MAX && (whole || pca_dist(v, top, scale) < limit)) {
            s_near[atomicAdd(&s_n_near, 1)] = (uint16_t) g;
        }
    }
    __syncthreads();
    const int n_piece = s_n_near*(PCA_GROUP/4);

    auto for_scores = [&](const auto & f) {
        constexpr int U = 4;
#pragma unroll 1
        for (int e = tid; e < n_piece; e += U*PCA_PICK_BLOCK) {
            float4 v[U];
            int    id[U];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int k = e + u*PCA_PICK_BLOCK;
                id[u] = -1;
                if (k < n_piece) {
                    id[u] = s_near[k/(PCA_GROUP/4)]*PCA_GROUP + k%(PCA_GROUP/4)*4;
                    v[u]  = *(const float4 *) (z + id[u]);
                }
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                if (id[u] >= 0) {
                    f(pca_dist(v[u].x, top, scale), id[u] + 0);
                    f(pca_dist(v[u].y, top, scale), id[u] + 1);
                    f(pca_dist(v[u].z, top, scale), id[u] + 2);
                    f(pca_dist(v[u].w, top, scale), id[u] + 3);
                }
            }
        }
    };

    int shift = max(0, 32 - __clz((int) (limit - 1)) - 8);
    for_scores([&](const uint32_t d, const int id) {
        if (d < limit) {
            atomicAdd(&s_bin[d >> shift], 1);
            const int k = atomicAdd(&s_n_keep, 1);
            if (k < PCA_KEEP) {
                s_keep_d[k] = d;
                s_keep_i[k] = id;
            }
        }
    });
    __syncthreads();
    const int n_keep = s_n_keep;

    auto for_kept = [&](const auto & f) {
        if (n_keep <= PCA_KEEP) {
#pragma unroll 1
            for (int k = tid; k < n_keep; k += PCA_PICK_BLOCK) {
                f(s_keep_d[k], s_keep_i[k]);
            }
        } else {
            for_scores(f);
        }
    };

    uint32_t base   = 0;
    int      before = 0; // tokens with a distance below base
    int      n_tie  = 0; // tokens to take from the ties at distance `limit`
#pragma unroll 1
    while (true) {
        const pca_cross c = pca_find_cross(s_bin, want - before, s_warp_i, &s_cross);
        if (c.bin < 0) {
            break; // fewer than `want` finite scores: all of them
        }
        base += (uint32_t) c.bin << shift;
        if (before + c.incl <= PCA_MAX_PICK) {
            limit = base + (1u << shift);
            break;
        }
        before += c.excl;
        if (shift == 0) {
            limit = base;
            n_tie = want - before;
            break;
        }
        const uint32_t end = base + (1u << shift);
        shift = max(0, shift - 8);
        if (tid < PCA_BINS) {
            s_bin[tid] = 0;
        }
        __syncthreads();
        for_kept([&](const uint32_t d, const int) {
            if (d >= base && d < end) {
                atomicAdd(&s_bin[(d - base) >> shift], 1);
            }
        });
        __syncthreads();
    }

    for_kept([&](const uint32_t d, const int id) {
        if (d < limit) {
            cand[atomicAdd(&s_n_out, 1)] = id;
        }
    });
    __syncthreads();

    if (n_tie > 0) {
        int n_seen = 0;
#pragma unroll 1
        for (int g0 = 0; g0 < ng && n_seen < n_tie; g0 += PCA_PICK_BLOCK) {
            const int     g = g0 + tid;
            const float * v = z + (size_t) g*PCA_GROUP;
            int n = 0;
#pragma unroll 1
            for (int i = 0; g < ng && i < PCA_GROUP; ++i) {
                n += pca_dist(v[i], top, scale) == limit;
            }
            int total;
            int k = n_seen + pca_block_scan(n, s_warp_i, total);
#pragma unroll 1
            for (int i = 0; n > 0 && i < PCA_GROUP && k < n_tie; ++i) {
                if (pca_dist(v[i], top, scale) == limit) {
                    cand[before + k++] = g*PCA_GROUP + i;
                }
            }
            n_seen += total;
        }
    }
    if (tid == 0) {
        cnt[row] = n_tie > 0 ? want : s_n_out;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// stage 2: exact scores of the candidates
// ---------------------------------------------------------------------------------------------------------------------

// A warp owns one super-block of 256 weights of a head row and a lane 8 of its weights. col() is the position of the k-th
// of them, dot() their product with the same 8 values of x. The arithmetic is that of dequantize_row_* in ggml-quants.c.
template <draft_head_pca_head_type HT> struct pca_head;

template <> struct pca_head<DRAFT_HEAD_PCA_HEAD_Q4_K> {
    static constexpr int SB_BYTES = sizeof(block_q4_K);
    struct data {
        uint4    h; // d, dmin, 12 bytes of 6-bit scales and mins
        uint32_t q;
    };
    static __device__ __forceinline__ int col(const int lane, const int k) {
        return (lane >> 3)*64 + (lane & 7)*4 + (k >> 2)*32 + (k & 3);
    }
    static __device__ __forceinline__ data load(const uint8_t * sb, const int lane) {
        data r;
        r.h = *(const uint4 *) sb;
        r.q = ((const uint32_t *) (sb + 16))[lane];
        return r;
    }
    static __device__ __forceinline__ void scale_min(const uint4 & h, const int j, float & sc, float & mn) {
        // get_scale_min_k4: h.y, h.z, h.w hold scales[0..3], [4..7], [8..11]
        const int      s = (j & 3)*8;
        const uint32_t a = h.y >> s;
        const uint32_t b = h.z >> s;
        const uint32_t c = h.w >> s;
        sc = (float) (j < 4 ? a & 63 : (c & 0xF)        | ((a >> 6) & 3) << 4);
        mn = (float) (j < 4 ? b & 63 : ((c >> 4) & 0xF) | ((b >> 6) & 3) << 4);
    }
    static __device__ __forceinline__ float dot(const data & r, const int lane, const float * x) {
        const float d    = pca_half(r.h.x & 0xFFFF);
        const float dmin = pca_half(r.h.x >> 16);
        float res = 0.0f;
#pragma unroll
        for (int hi = 0; hi < 2; ++hi) {
            float sc, mn;
            scale_min(r.h, (lane >> 3)*2 + hi, sc, mn);
            const float ds = d*sc;
            const float dm = dmin*mn;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                res += (ds*(float) ((r.q >> (8*i + 4*hi)) & 0xF) - dm)*x[hi*4 + i];
            }
        }
        return res;
    }
};

template <> struct pca_head<DRAFT_HEAD_PCA_HEAD_Q6_K> {
    static constexpr int SB_BYTES = sizeof(block_q6_K);
    struct data {
        uint16_t ql[2];
        uint16_t qh;
        uint16_t d;
        int8_t   sc[4];
    };
    static __device__ __forceinline__ int col(const int lane, const int k) {
        return (lane >> 4)*128 + (lane & 15)*2 + (k >> 1)*32 + (k & 1);
    }
    static __device__ __forceinline__ data load(const uint8_t * sb, const int lane) {
        // rows are 2-byte aligned only
        const int n = lane >> 4;
        const int p = lane & 15;
        data r;
        r.ql[0] = ((const uint16_t *) (sb + n*64))[p];
        r.ql[1] = ((const uint16_t *) (sb + n*64 + 32))[p];
        r.qh    = ((const uint16_t *) (sb + 128 + n*32))[p];
        r.d     = *(const uint16_t *) (sb + 208);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            r.sc[m] = (int8_t) sb[192 + n*8 + m*2 + (p >> 3)];
        }
        return r;
    }
    static __device__ __forceinline__ float dot(const data & r, const int, const float * x) {
        const float d = pca_half(r.d);
        float res = 0.0f;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const float ds = d*(float) r.sc[m];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int lo = (r.ql[m & 1] >> (8*i + (m >> 1)*4)) & 0xF;
                const int hi = (r.qh >> (8*i + m*2)) & 3;
                res += ds*(float) ((lo | hi << 4) - 32)*x[m*2 + i];
            }
        }
        return res;
    }
};

template <> struct pca_head<DRAFT_HEAD_PCA_HEAD_Q8_0> {
    static constexpr int SB_BYTES = 8*sizeof(block_q8_0);
    struct data {
        uint16_t d;
        uint16_t q[4];
    };
    static __device__ __forceinline__ int col(const int lane, const int k) {
        return lane*8 + k;
    }
    static __device__ __forceinline__ data load(const uint8_t * sb, const int lane) {
        const uint16_t * b = (const uint16_t *) (sb + (lane >> 2)*sizeof(block_q8_0));
        data r;
        r.d = b[0];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            r.q[i] = b[1 + (lane & 3)*4 + i];
        }
        return r;
    }
    static __device__ __forceinline__ float dot(const data & r, const int, const float * x) {
        const float d = pca_half(r.d);
        float res = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            res += (float) (int8_t) (r.q[i] & 0xFF)*d*x[2*i] + (float) (int8_t) (r.q[i] >> 8)*d*x[2*i + 1];
        }
        return res;
    }
};

template <> struct pca_head<DRAFT_HEAD_PCA_HEAD_F16> {
    static constexpr int SB_BYTES = 512;
    struct data {
        uint4 v;
    };
    static __device__ __forceinline__ int col(const int lane, const int k) {
        return lane*8 + k;
    }
    static __device__ __forceinline__ data load(const uint8_t * sb, const int lane) {
        return { ((const uint4 *) sb)[lane] };
    }
    static __device__ __forceinline__ float dot(const data & r, const int, const float * x) {
        return pca_half(r.v.x & 0xFFFF)*x[0] + pca_half(r.v.x >> 16)*x[1] + pca_half(r.v.y & 0xFFFF)*x[2] + pca_half(r.v.y >> 16)*x[3] +
               pca_half(r.v.z & 0xFFFF)*x[4] + pca_half(r.v.z >> 16)*x[5] + pca_half(r.v.w & 0xFFFF)*x[6] + pca_half(r.v.w >> 16)*x[7];
    }
};

static constexpr int PCA_MIN_SPLITS = 16;
static constexpr int PCA_SPLIT_CAND = PCA_MAX_PICK/PCA_MIN_SPLITS;

// A block spans the whole width and scores every n_split-th candidate of a row, so x stays in registers, the reads of a block
// are independent, and one row already has work for every SM.
template <draft_head_pca_head_type HT>
static __global__ void __launch_bounds__(DRAFT_HEAD_PCA_MAX_WIDTH/8) k_pca_rescore(
        const float * __restrict__ x, const uint8_t * __restrict__ head, const int width,
        const int32_t * __restrict__ cand, const int32_t * __restrict__ cnt, const int n_split,
        const float logit_scale, const float softcap, float * __restrict__ exact) {
    using H = pca_head<HT>;

    __shared__ float s_part[DRAFT_HEAD_PCA_MAX_WIDTH/256][PCA_SPLIT_CAND];

    const int lane  = threadIdx.x & 31;
    const int warp  = threadIdx.x >> 5;
    const int n_sb  = width >> 8;
    const int split = blockIdx.x;
    const int row   = blockIdx.y;
    const int n     = (cnt[row] - split + n_split - 1)/n_split;
    if (n <= 0) {
        return;
    }
    cand  += (size_t) row*PCA_MAX_PICK + split;
    exact += (size_t) row*PCA_MAX_PICK + split;

    float xv[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        xv[k] = x[(size_t) row*width + warp*256 + H::col(lane, k)];
    }

#pragma unroll 1
    for (int i = 0; i < n; i += 4) {
        typename H::data r[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int id = cand[(size_t) min(i + j, n - 1)*n_split];
            r[j] = H::load(head + ((size_t) id*n_sb + warp)*H::SB_BYTES, lane);
        }
        float s = pca_fold4(H::dot(r[0], lane, xv), H::dot(r[1], lane, xv), H::dot(r[2], lane, xv), H::dot(r[3], lane, xv), lane);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 16);
        if (lane < 4 && i + lane < n) {
            s_part[warp][i + lane] = s;
        }
    }
    __syncthreads();

    if (threadIdx.x < n) {
        float s = 0.0f;
#pragma unroll 1
        for (int w = 0; w < n_sb; ++w) {
            s += s_part[w][threadIdx.x];
        }
        if (logit_scale != 0.0f) {
            s *= logit_scale;
        }
        if (softcap > 0.0f) {
            s = tanhf(s*(1.0f/softcap))*softcap;
        }
        exact[(size_t) threadIdx.x*n_split] = pca_finite(s);
    }
}

// one block per row: an entry's place is the number of entries before it in (score descending, id ascending) order
static __global__ void __launch_bounds__(PCA_MAX_PICK) k_pca_top_k(
        const float * __restrict__ exact, const int32_t * __restrict__ cand, const int32_t * __restrict__ cnt, const int top_k,
        int32_t * __restrict__ out_ids, float * __restrict__ out_scores) {
    __shared__ uint64_t s_key[PCA_MAX_PICK];

    const int tid = threadIdx.x;
    const int row = blockIdx.x;
    const int n   = cnt[row];

    out_ids    += (size_t) row*top_k;
    out_scores += (size_t) row*top_k;

    float    score = 0.0f;
    int32_t  id    = 0;
    uint64_t key   = 0;
    if (tid < n) {
        score = exact[(size_t) row*PCA_MAX_PICK + tid];
        id    = cand [(size_t) row*PCA_MAX_PICK + tid];
        uint32_t u = __float_as_uint(score + 0.0f); // -0 and +0 are equal
        u   = u & 0x80000000u ? ~u : u | 0x80000000u;
        key = (uint64_t) u << 32 | (uint32_t) (INT_MAX - id);
    }
    s_key[tid] = key; // empty slots are never before an entry
    __syncthreads();

    if (tid < n) {
        int place = 0;
#pragma unroll 1
        for (int i = 0; i < n; i += 8) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                place += s_key[i + j] > key;
            }
        }
        if (place < top_k) {
            out_ids   [place] = id;
            out_scores[place] = score;
        }
    } else if (tid < top_k) {
        out_ids   [tid] = -1;
        out_scores[tid] = -INFINITY;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// host side
// ---------------------------------------------------------------------------------------------------------------------

static int pca_vocab_stride(const int n_vocab) {
    return (n_vocab + PCA_SCORE_ROWS - 1)/PCA_SCORE_ROWS*PCA_SCORE_ROWS;
}

static int pca_device_sms() {
    static std::atomic<int> cache[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        return 32;
    }
    int n = cache[dev].load(std::memory_order_relaxed);
    if (n == 0) {
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) {
            return 32;
        }
        cache[dev].store(n, std::memory_order_relaxed);
    }
    return n;
}

bool draft_head_pca_supported(const draft_head_pca_args & a) {
    return a.n_rows >= 1 && a.n_rows <= DRAFT_HEAD_PCA_MAX_ROWS &&
        a.rank    >= 256 && a.rank    <= DRAFT_HEAD_PCA_MAX_RANK  && a.rank  % 256 == 0 &&
        a.width   >= 256 && a.width   <= DRAFT_HEAD_PCA_MAX_WIDTH && a.width % 256 == 0 &&
        a.top_k   >= 1   && a.top_k   <= DRAFT_HEAD_PCA_MAX_TOP_K && a.pick >= a.top_k && a.pick <= DRAFT_HEAD_PCA_MAX_PICK &&
        a.n_vocab >= 1   && a.n_vocab <= DRAFT_HEAD_PCA_MAX_VOCAB;
}

size_t draft_head_pca_code_bytes(const draft_head_pca_screen_type type, const int rank) {
    return type == DRAFT_HEAD_PCA_SCREEN_Q4_0 ? rank/2 : rank;
}

static size_t pca_scratch_layout(const draft_head_pca_args & a, draft_head_pca_scratch * out) {
    char * base = (char *) a.scratch;
    size_t off  = 0;
    auto place = [&](const size_t bytes) {
        const size_t cur = off;
        off += (bytes + 255)/256*256;
        return cur;
    };
    const size_t t      = a.n_rows;
    const size_t stride = pca_vocab_stride(a.n_vocab);
    const size_t o_part  = place(t*(a.width/256)*a.rank*sizeof(float));
    const size_t o_low_q = place(t*a.rank);
    const size_t o_low_d = place(t*(a.rank/32)*sizeof(float));
    const size_t o_low_s = place(t*(a.rank/32)*sizeof(int));
    const size_t o_z     = place(t*stride*sizeof(float));
    const size_t o_gmax  = place(t*(stride/PCA_GROUP)*sizeof(float));
    const size_t o_cand  = place(t*PCA_MAX_PICK*sizeof(int32_t));
    const size_t o_cnt   = place(t*sizeof(int32_t));
    const size_t o_exact = place(t*PCA_MAX_PICK*sizeof(float));
    if (out != nullptr) {
        out->part  = (float *)   (base + o_part);
        out->low_q = (int8_t *)  (base + o_low_q);
        out->low_d = (float *)   (base + o_low_d);
        out->low_s = (int *)     (base + o_low_s);
        out->z     = (float *)   (base + o_z);
        out->gmax  = (float *)   (base + o_gmax);
        out->cand  = (int32_t *) (base + o_cand);
        out->cnt   = (int32_t *) (base + o_cnt);
        out->exact = (float *)   (base + o_exact);
    }
    return off;
}

size_t draft_head_pca_scratch_size(const draft_head_pca_args & args) {
    return pca_scratch_layout(args, nullptr);
}

draft_head_pca_scratch draft_head_pca_scratch_view(const draft_head_pca_args & args) {
    draft_head_pca_scratch res;
    pca_scratch_layout(args, &res);
    return res;
}

void draft_head_pca_split_screen(
        const draft_head_pca_screen_type type, const void * rows, const int64_t n_vocab, const int rank, void * codes, void * scales) {
    const size_t    n_code = type == DRAFT_HEAD_PCA_SCREEN_Q4_0 ? QK4_0/2 : QK8_0;
    const int64_t   n_blk  = n_vocab*(rank/32);
    const uint8_t * src    = (const uint8_t *) rows;
    uint8_t       * dst_q  = (uint8_t *) codes;
    uint8_t       * dst_d  = (uint8_t *) scales;
    for (int64_t i = 0; i < n_blk; ++i) {
        std::memcpy(dst_d + i*2,      src,     2);
        std::memcpy(dst_q + i*n_code, src + 2, n_code);
        src += 2 + n_code;
    }
}

template <int T>
static void pca_launch_score(const draft_head_pca_args & a, const draft_head_pca_scratch & s, cudaStream_t stream) {
    const int n_part = a.width/256;
    const int stride = pca_vocab_stride(a.n_vocab);
    const int block  = a.rank/8;

    k_pca_project<T><<<dim3(n_part, a.rank/32), 32, 0, stream>>>(a.x, (const uint16_t *) a.basis, a.width, a.rank, s.part);
    k_pca_quantize<<<dim3(a.rank/32, T), 32, 0, stream>>>(s.part, n_part, a.rank, s.low_q, s.low_d, s.low_s);

    const uint4    * codes  = (const uint4 *)    a.screen_codes;
    const uint16_t * scales = (const uint16_t *) a.screen_scales;
    if (a.screen_type == DRAFT_HEAD_PCA_SCREEN_Q4_0) {
        k_pca_score<T, true><<<stride/PCA_SCORE_ROWS, block, 0, stream>>>(codes, scales, s.low_q, s.low_d, s.low_s, a.rank, a.n_vocab, stride, s.z, s.gmax);
    } else {
        k_pca_score<T, false><<<stride/PCA_SCORE_ROWS, block, 0, stream>>>(codes, scales, s.low_q, s.low_d, s.low_s, a.rank, a.n_vocab, stride, s.z, s.gmax);
    }
}

void draft_head_pca_stage1_score(const draft_head_pca_args & args, cudaStream_t stream) {
    const draft_head_pca_scratch s = draft_head_pca_scratch_view(args);
    switch (args.n_rows) {
        case 1: pca_launch_score<1>(args, s, stream); break;
        case 2: pca_launch_score<2>(args, s, stream); break;
        case 3: pca_launch_score<3>(args, s, stream); break;
        case 4: pca_launch_score<4>(args, s, stream); break;
        case 5: pca_launch_score<5>(args, s, stream); break;
        case 6: pca_launch_score<6>(args, s, stream); break;
        case 7: pca_launch_score<7>(args, s, stream); break;
        case 8: pca_launch_score<8>(args, s, stream); break;
        default: break;
    }
}

void draft_head_pca_stage1_pick(const draft_head_pca_args & args, cudaStream_t stream) {
    const draft_head_pca_scratch s = draft_head_pca_scratch_view(args);
    k_pca_pick<<<args.n_rows, PCA_PICK_BLOCK, 0, stream>>>(s.z, s.gmax, args.n_vocab, pca_vocab_stride(args.n_vocab), args.pick, s.cand, s.cnt);
}

template <draft_head_pca_head_type HT>
static void pca_launch_rescore(const draft_head_pca_args & a, const draft_head_pca_scratch & s, cudaStream_t stream) {
    // one block per SM for a single row, two per SM (what the registers hold) for more
    const int n_sm    = pca_device_sms();
    const int want    = a.n_rows == 1 ? n_sm : 2*n_sm/a.n_rows;
    const int n_split = want < PCA_MIN_SPLITS ? PCA_MIN_SPLITS : want > 128 ? 128 : want;
    k_pca_rescore<HT><<<dim3(n_split, a.n_rows), a.width/8, 0, stream>>>(a.x, (const uint8_t *) a.head, a.width, s.cand, s.cnt, n_split, a.logit_scale, a.softcap, s.exact);
}

void draft_head_pca_stage2(const draft_head_pca_args & args, cudaStream_t stream) {
    const draft_head_pca_scratch s = draft_head_pca_scratch_view(args);
    switch (args.head_type) {
        case DRAFT_HEAD_PCA_HEAD_Q4_K: pca_launch_rescore<DRAFT_HEAD_PCA_HEAD_Q4_K>(args, s, stream); break;
        case DRAFT_HEAD_PCA_HEAD_Q6_K: pca_launch_rescore<DRAFT_HEAD_PCA_HEAD_Q6_K>(args, s, stream); break;
        case DRAFT_HEAD_PCA_HEAD_Q8_0: pca_launch_rescore<DRAFT_HEAD_PCA_HEAD_Q8_0>(args, s, stream); break;
        case DRAFT_HEAD_PCA_HEAD_F16:  pca_launch_rescore<DRAFT_HEAD_PCA_HEAD_F16> (args, s, stream); break;
    }
    k_pca_top_k<<<args.n_rows, PCA_MAX_PICK, 0, stream>>>(s.exact, s.cand, s.cnt, args.top_k, args.out_ids, args.out_scores);
}

bool draft_head_pca_launch(const draft_head_pca_args & args, cudaStream_t stream) {
    if (!draft_head_pca_supported(args)) {
        return false;
    }
    draft_head_pca_stage1_score(args, stream);
    draft_head_pca_stage1_pick (args, stream);
    draft_head_pca_stage2      (args, stream);
    return true;
}

#endif
