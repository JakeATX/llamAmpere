// See amp-ids.cuh
#include "amp-ids.cuh"
#include "ggml-defaults.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>

static constexpr int AMP_IDS_BLOCKS  = 16;
static constexpr int AMP_IDS_THREADS = 256;
static constexpr int AMP_IDS_EXPERTS = 1024;
static constexpr int AMP_IDS_WARPS   = AMP_IDS_THREADS/32;

int64_t ggml_cuda_amp_ids_scratch(const int n_expert) {
    return (int64_t) AMP_IDS_BLOCKS*n_expert;
}

// a place in expert e's list for every lane
static __device__ __forceinline__ int amp_ids_reserve(int * cnt, const int e) {
    const unsigned peers  = __match_any_sync(__activemask(), e);
    const int      leader = __ffs(peers) - 1;
    int base = 0;
    if ((int) threadIdx.x % 32 == leader) {
        base = atomicAdd(cnt + e, __popc(peers));
    }
    return __shfl_sync(peers, base, leader) + __popc(peers & ((1u << threadIdx.x % 32) - 1));
}

// The same place in every run: the pairs [p0, p1) are one warp's own, taken in their order, and at[e] (this warp's own too) is the next place of expert e.
// So an expert's rows are sorted by token, and a token's tile and place in it, thus every bit of its result, do not depend on which warp was faster.
template <typename F>
static __device__ __forceinline__ void amp_ids_in_order(const ggml_cuda_amp_ids_args & a, const int p0, const int p1, int * at, F put) {
    const unsigned below = (1u << threadIdx.x % 32) - 1;
    for (int p = p0; p < p1; p += 32) {
        const int q = p + (int) (threadIdx.x % 32), u = q % a.n_used, t = q/a.n_used;
        int e = -1;
        if (q < p1) {
            e = *(const int *) (a.ids + u*a.nb0 + t*a.nb1);
        }
        if (e < 0 || e >= a.n_expert) {
            e = -1;
        }
        const unsigned peers = __match_any_sync(~0u, e);
        if (e >= 0) {
            put(at[e] + __popc(peers & below), t, u);
        }
        __syncwarp(); // all have read their place before one of them moves it
        if (e >= 0 && (peers & below) == 0) {
            at[e] += __popc(peers);
        }
        __syncwarp();
    }
}

__launch_bounds__(AMP_IDS_THREADS)
static __global__ void amp_ids_fill_sorted(const ggml_cuda_amp_ids_args a) {
    __shared__ int at[AMP_IDS_WARPS*AMP_IDS_EXPERTS];
    const int b = blockIdx.x, w = threadIdx.x/32, E = a.n_expert;
    const int p0 = (int) ((int64_t) a.n_tok*b/AMP_IDS_BLOCKS)*a.n_used, n = (int) ((int64_t) a.n_tok*(b + 1)/AMP_IDS_BLOCKS)*a.n_used - p0;
    const int w0 = p0 + (int) ((int64_t) n*w/AMP_IDS_WARPS), w1 = p0 + (int) ((int64_t) n*(w + 1)/AMP_IDS_WARPS);
    int * rows = a.out + 5 + 2*E + 1;
    int * cols = rows + (int64_t) a.n_used*a.n_tok;
    for (int i = threadIdx.x; i < AMP_IDS_WARPS*E; i += AMP_IDS_THREADS) {
        at[i] = 0;
    }
    __syncthreads();
    amp_ids_in_order(a, w0, w1, at + w*E, [](int, int, int) {});
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += AMP_IDS_THREADS) {
        int s = a.hist[b*E + e];
#pragma unroll
        for (int v = 0; v < AMP_IDS_WARPS; ++v) {
            const int c = at[v*E + e];
            at[v*E + e] = s;
            s += c;
        }
    }
    __syncthreads();
    amp_ids_in_order(a, w0, w1, at + w*E, [&](const int k, const int t, const int u) {
        rows[k] = t*a.ne11 + u % a.ne11;
        cols[k] = t*a.n_used + u;
    });
}

template <bool FILL>
__launch_bounds__(AMP_IDS_THREADS)
static __global__ void amp_ids_pairs(const ggml_cuda_amp_ids_args a) {
    __shared__ int cnt[AMP_IDS_EXPERTS];
    const int b  = blockIdx.x;
    int *     h  = a.hist + b*a.n_expert;
    const int t0 = (int) ((int64_t) a.n_tok*b/AMP_IDS_BLOCKS), t1 = (int) ((int64_t) a.n_tok*(b + 1)/AMP_IDS_BLOCKS);
    int * rows = a.out + 5 + 2*a.n_expert + 1;
    int * cols = rows + (int64_t) a.n_used*a.n_tok;
    for (int e = threadIdx.x; e < a.n_expert; e += AMP_IDS_THREADS) {
        cnt[e] = FILL ? h[e] : 0;
    }
    __syncthreads();
    for (int p = threadIdx.x; p < (t1 - t0)*a.n_used; p += AMP_IDS_THREADS) {
        const int u = p % a.n_used, t = t0 + p/a.n_used;
        const int e = *(const int *) (a.ids + u*a.nb0 + t*a.nb1);
        if (e >= 0 && e < a.n_expert) {
            const int k = amp_ids_reserve(cnt, e);
            if constexpr (FILL) {
                rows[k] = t*a.ne11 + u % a.ne11;
                cols[k] = t*a.n_used + u;
            }
        }
    }
    if constexpr (!FILL) {
        __syncthreads();
        for (int e = threadIdx.x; e < a.n_expert; e += AMP_IDS_THREADS) {
            h[e] = cnt[e];
        }
    }
}

typedef unsigned long long amp_ids_sums; // four sums of 16 bits: active experts, tiles of 32, 64 and 128 rows

// Two experts per thread. hist[AMP_IDS_BLOCKS][n_expert]: rows of an expert in each part of the tokens, turned into the place of the part's first one.
static __device__ __forceinline__ void amp_ids_sum_body(const ggml_cuda_amp_ids_args & a, int * hist, int * wc, amp_ids_sums * wt) {
    const int tid = threadIdx.x, lane = tid % 32, warp = tid/32;
    int c[2]; // rows of the expert; hist: rows of the same expert in the blocks before
    amp_ids_sums t[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int e = 2*tid + i;
        c[i] = 0;
        if (e < a.n_expert) {
            for (int b = 0; b < AMP_IDS_BLOCKS; ++b) {
                int * h = hist + b*a.n_expert + e;
                const int v = *h;
                *h = c[i];
                c[i] += v;
            }
        }
        const int rem = c[i] % 128;
        t[i] = (amp_ids_sums) (c[i] > 0) | (amp_ids_sums) (rem > 0 && rem <= 32) << 16 | (amp_ids_sums) (rem > 32 && rem <= 64) << 32 |
               (amp_ids_sums) (c[i]/128 + (rem > 64)) << 48;
    }
    int          sc = c[0] + c[1];
    amp_ids_sums st = t[0] + t[1];
#pragma unroll
    for (int m = 1; m < 32; m *= 2) {
        const int          oc = __shfl_up_sync(~0u, sc, m);
        const amp_ids_sums ot = __shfl_up_sync(~0u, st, m);
        if (lane >= m) {
            sc += oc;
            st += ot;
        }
    }
    if (lane == 31) {
        wc[warp] = sc;
        wt[warp] = st;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        sc += wc[w];
        st += wt[w];
    }
    const auto field = [](const amp_ids_sums v, const int i) { return (int) (v >> 16*i & 0xffff); };
    int * exps = a.out + 5;
    int * off  = exps + a.n_expert;
    int * tiles[3]; // 128, 64, 32 rows
    tiles[0] = off + a.n_expert + 1 + 2*(int64_t) a.n_used*a.n_tok;
    tiles[1] = tiles[0] + 2*a.max_tiles[0];
    tiles[2] = tiles[1] + 2*a.max_tiles[1];
    if (tid == AMP_IDS_EXPERTS/2 - 1) {
        a.out[0] = field(st, 0);
        for (int k = 0; k < 3; ++k) {
            a.out[1 + k] = min(field(st, 3 - k), a.max_tiles[k]);
        }
        a.out[4] = a.n_used*a.n_tok - sc;
        off[field(st, 0)] = sc;
    }
    sc -= c[0] + c[1];
    st -= t[0] + t[1];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int e = 2*tid + i;
        if (c[i] > 0) {
            for (int b = 0; b < AMP_IDS_BLOCKS; ++b) {
                hist[b*a.n_expert + e] += sc;
            }
            const int at = field(st, 0);
            exps[at] = e;
            off[at]  = sc;
            for (int k = 0; k < 3; ++k) {
                for (int j = 0; j < field(t[i], 3 - k); ++j) {
                    const int s = field(st, 3 - k) + j;
                    if (s < a.max_tiles[k]) {
                        tiles[k][2*s]     = at;
                        tiles[k][2*s + 1] = (k == 0 ? j : c[i]/128)*128;
                    }
                }
            }
        }
        sc += c[i];
        st += t[i];
    }
}

__launch_bounds__(AMP_IDS_EXPERTS/2)
static __global__ void amp_ids_sum(const ggml_cuda_amp_ids_args a) {
    __shared__ int          wc[AMP_IDS_EXPERTS/64];
    __shared__ amp_ids_sums wt[AMP_IDS_EXPERTS/64];
    amp_ids_sum_body(a, a.hist, wc, wt);
}

// Short prompts: all three steps in one block. A part is a warp here.
__launch_bounds__(AMP_IDS_EXPERTS/2)
static __global__ void amp_ids_one(const ggml_cuda_amp_ids_args a) {
    static_assert(AMP_IDS_EXPERTS/64 == AMP_IDS_BLOCKS, "one warp per part");
    __shared__ int          at[AMP_IDS_BLOCKS*AMP_IDS_EXPERTS];
    __shared__ int          wc[AMP_IDS_EXPERTS/64];
    __shared__ amp_ids_sums wt[AMP_IDS_EXPERTS/64];
    const int w = threadIdx.x/32, E = a.n_expert, n = a.n_tok*a.n_used, w0 = n*w/AMP_IDS_BLOCKS, w1 = n*(w + 1)/AMP_IDS_BLOCKS;
    int * rows = a.out + 5 + 2*E + 1;
    int * cols = rows + n;
    for (int i = threadIdx.x; i < AMP_IDS_BLOCKS*E; i += AMP_IDS_EXPERTS/2) {
        at[i] = 0;
    }
    __syncthreads();
    amp_ids_in_order(a, w0, w1, at + w*E, [](int, int, int) {});
    __syncthreads();
    amp_ids_sum_body(a, at, wc, wt);
    __syncthreads();
    amp_ids_in_order(a, w0, w1, at + w*E, [&](const int k, const int t, const int u) {
        rows[k] = t*a.ne11 + u % a.ne11;
        cols[k] = t*a.n_used + u;
    });
}

static bool amp_ids_on(const int cc) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_IDS");
        return e && e[0] ? atoi(e) != 0 : !ggml_defaults_legacy();
    }();
    return on && ampere_mma_available(cc) && cc >= 800 && cc < 890;
}

static bool amp_ids_sorted() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_IDS_SORTED");
        return !(e && e[0]) || atoi(e) != 0;
    }();
    return on;
}

bool ggml_cuda_amp_ids(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_ids_args & a) {
    const int64_t pairs  = (int64_t) a.n_used*a.n_tok;
    const bool    sorted = amp_ids_sorted(), many = pairs >= (sorted ? 4096 : 8192); // fewer: one block is as fast
    if (!amp_ids_on(ggml_cuda_info().devices[ctx.device].cc) || a.n_expert > AMP_IDS_EXPERTS || !(many || sorted) || pairs > (1 << 22) ||
            *std::max_element(a.max_tiles, a.max_tiles + 3) > 65535) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    if (many) {
        amp_ids_pairs<false><<<AMP_IDS_BLOCKS, AMP_IDS_THREADS, 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
        amp_ids_sum<<<1, AMP_IDS_EXPERTS/2, 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
        if (sorted) {
            amp_ids_fill_sorted<<<AMP_IDS_BLOCKS, AMP_IDS_THREADS, 0, stream>>>(a);
        } else {
            amp_ids_pairs<true><<<AMP_IDS_BLOCKS, AMP_IDS_THREADS, 0, stream>>>(a);
        }
    } else {
        amp_ids_one<<<1, AMP_IDS_EXPERTS/2, 0, stream>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_IDS] expert map of a prompt built by %d blocks, rows %s (first: %d tokens, %d of %d experts); GGML_CUDA_AMP_IDS=0 turns it off, "
                "GGML_CUDA_AMP_IDS_SORTED=0 the sorting\n", many ? AMP_IDS_BLOCKS : 1, sorted ? "sorted by token" : "in order of arrival", a.n_tok, a.n_used, a.n_expert);
    }
    return true;
}
