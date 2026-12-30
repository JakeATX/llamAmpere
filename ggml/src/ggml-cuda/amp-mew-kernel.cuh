#pragma once
// Kernels of amp-mew.cu (also built by the lane's microbench): gate and up products of 9 to 32 tokens with their selected experts. Tokens of several users share a
// part of their experts, so the routes (selected expert of a token) are put together by expert first: a tile is one expert with 1 to 4 routes, and a block takes R rows
// of a tile, reads and unpacks them once and multiplies them with the activation of each of its routes.
#include "amp-me-kernel.cuh"

#define AMP_MEW_ROUTES 512
#define AMP_MEW_COLS   4
struct amp_mew_tile {
    int expert, n;            // n = 0: no tile
    int route[AMP_MEW_COLS];  // token*n_used + place
    int pad[2];
};
static_assert(sizeof(amp_mew_tile) == 32, "two loads of 16 bytes");

// One block, one thread per route. The tiles follow the order in which their experts come up; the table has as many entries as routes, those behind the last tile get n = 0
static __global__ void amp_mew_tiles_kernel(const int32_t * ids, const size_t ids_stride, const int n_used, const int routes, const int width, amp_mew_tile * out) {
    __shared__ int4 id4[AMP_MEW_ROUTES/4];
    __shared__ int4 ld4[AMP_MEW_ROUTES/4];
    int * id = (int *) id4;
    int * ld = (int *) ld4;
    const int q = threadIdx.x, me = q < routes ? ids[q/n_used*ids_stride + q%n_used] : INT_MIN;
    id[q] = me;
    __syncthreads();
    const int n4 = (routes + 3)/4;
    int rank = 0, total = 0;
    for (int i = 0; i < n4; ++i) {
        const int4 v = id4[i];
        const int  a = v.x == me, b = v.y == me, c = v.z == me, d = v.w == me;
        total += a + b + c + d;
        rank  += (a && 4*i < q) + (b && 4*i + 1 < q) + (c && 4*i + 2 < q) + (d && 4*i + 3 < q);
    }
    ld[q] = q < routes && rank % width == 0;
    __syncthreads();
    const int first = rank - rank % width; // which of the routes with this expert opened the tile
    int seen = 0, tiles = 0, mine = 0;
    for (int i = 0; i < n4; ++i) {
        const int4 v = id4[i], l = ld4[i];
        const int  s[4] = { v.x == me, v.y == me, v.z == me, v.w == me }, o[4] = { l.x, l.y, l.z, l.w };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            mine   = s[k] && seen == first ? tiles : mine;
            seen  += s[k];
            tiles += o[k];
        }
    }
    if (q < routes) {
        out[mine].route[rank - first] = q;
        if (rank == first) {
            out[mine].expert = me;
            out[mine].n      = min(width, total - rank);
        }
        if (q >= tiles) {
            out[q].n = 0;
        }
    }
}

// Sums of 32 lanes each: v[i] of all lanes ends in the lanes whose low bits are i. M a power of 2
template <int M>
static __device__ __forceinline__ float amp_mew_reduce(float (&v)[M], const int lane) {
    int bit = 1;
    for (int m = M; m > 1; m /= 2, bit *= 2) {
        const bool up = (lane & bit) != 0;
#pragma unroll
        for (int i = 0; i < m/2; ++i) {
            const float keep = up ? v[2*i + 1] : v[2*i], give = up ? v[2*i] : v[2*i + 1];
            v[i] = keep + __shfl_sync(0xffffffffu, give, lane ^ bit);
        }
    }
    float r = v[0];
    for (; bit < 32; bit *= 2) {
        r += __shfl_sync(0xffffffffu, r, lane ^ bit);
    }
    return r;
}

template <typename C, int P, int R, int glu, int n>
static __device__ __forceinline__ void amp_mew_body(const amp_me_args & a, const typename C::lane & L, const amp_mew_tile & t, const int row0,
                                                    float (*part)[32], const ggml_glu_op glu_op, const float glu_limit) {
    constexpr int S = glu != 0 ? 2*R : R, Z = n == 3 ? 4 : n; // rows, then gate rows; places for the sums of a row
    const int lane = threadIdx.x, warp = threadIdx.y, nb = t.expert < 0 ? 0 : a.K/C::qk; // below 0: a route that another device computes, its result is 0
    const char * p[S];
    const char * act[n];
#pragma unroll
    for (int r = 0; r < S; ++r) {
        const size_t row = min(row0 + r%R, a.nrows - 1);
        p[r] = r < R ? a.x + t.expert*(int64_t) a.nb2 + row*a.nb1 : a.gate + t.expert*(int64_t) a.gb2 + row*a.gb1;
    }
#pragma unroll
    for (int c = 0; c < n; ++c) {
        const int tok = t.route[c]/a.n_used, e = t.route[c] - tok*a.n_used;
        act[c] = a.act + tok*a.act_t + e*a.act_e;
    }
    float up[R*Z] = {}, gt[glu != 0 ? R*Z : 1] = {};
    for (int k = C::step*warp + C::blk(lane); k < nb; k += C::step*P) {
        typename C::act y[n];
        typename C::hot w[S];
#pragma unroll
        for (int r = 0; r < S; ++r) {
            C::load(w[r], p[r] + (size_t) k*C::bs, L);
        }
#pragma unroll
        for (int c = 0; c < n; ++c) {
            y[c] = C::load_act(act[c], a.K, k, L);
        }
#pragma unroll
        for (int r = 0; r < S; ++r) { // unpacked once: the compiler joins what the products of a row have in common
#pragma unroll
            for (int c = 0; c < n; ++c) {
                (r < R ? up[(r%R)*Z + c] : gt[glu != 0 ? (r%R)*Z + c : 0]) += C::dot(w[r], y[c], L, p[r] + (size_t) k*C::bs);
            }
        }
    }
    float u = amp_mew_reduce<R*Z>(up, lane), g = 0.0f;
    if constexpr (glu != 0) {
        g = amp_mew_reduce<R*Z>(gt, lane);
    }
    if constexpr (P > 1) {
        if (warp > 0) {
            part[2*(warp - 1)][lane] = u;
            if constexpr (glu != 0) {
                part[2*(warp - 1) + 1][lane] = g;
            }
        }
        __syncthreads();
        if (warp > 0) {
            return;
        }
#pragma unroll
        for (int l = 0; l < P - 1; ++l) {
            u += part[2*l][lane];
            g += glu != 0 ? part[2*l + 1][lane] : 0.0f;
        }
    }
    const int r = lane/Z, c = lane%Z, row = row0 + r;
    if (r >= R || c >= n || row >= a.nrows) {
        return;
    }
    if (t.expert >= 0) {
        u += a.bias ? __ldg(a.bias + t.expert*a.bias_n + row) : 0.0f;
        g += glu != 0 && a.gate_bias ? __ldg(a.gate_bias + t.expert*a.gate_bias_n + row) : 0.0f;
    }
    a.dst[(size_t) t.route[c]*a.ld + row] = glu != 0 ? amp_mv_glu(glu == 1 ? GGML_GLU_OP_SWIGLU : glu_op, u, g, glu_limit) : u;
}

// blockIdx = { R rows, tile, group of rows } as in amp_me_kernel
template <typename C, int P, int R, int glu>
__launch_bounds__(32*P, 1)
static __global__ void amp_mew_kernel(const amp_me_args a, const amp_mew_tile * tiles, const ggml_glu_op glu_op, const float glu_limit) {
    const int row0 = R*(blockIdx.z*gridDim.x + blockIdx.x);
    amp_mew_tile t;
    ((int4 *) &t)[0] = __ldg((const int4 *) (tiles + blockIdx.y));
    if (row0 >= a.nrows || t.n == 0) {
        return;
    }
    ((int4 *) &t)[1] = __ldg((const int4 *) (tiles + blockIdx.y) + 1);
    __shared__ float part[P > 1 ? 2*(P - 1) : 1][32];
    const typename C::lane L = C::mk_lane(threadIdx.x);
    switch (t.n) {
        case 1:  amp_mew_body<C, P, R, glu, 1>(a, L, t, row0, part, glu_op, glu_limit); break;
        case 2:  amp_mew_body<C, P, R, glu, 2>(a, L, t, row0, part, glu_op, glu_limit); break;
        case 3:  amp_mew_body<C, P, R, glu, 3>(a, L, t, row0, part, glu_op, glu_limit); break;
        default: amp_mew_body<C, P, R, glu, 4>(a, L, t, row0, part, glu_op, glu_limit); break;
    }
}
