// See amp-ids.cuh
#include "amp-ids.cuh"
#include "ggml-defaults.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>

static constexpr int AMP_IDS_BLOCKS  = 16;
static constexpr int AMP_IDS_THREADS = 256;
static constexpr int AMP_IDS_EXPERTS = 1024;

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

// two experts per thread
__launch_bounds__(AMP_IDS_EXPERTS/2)
static __global__ void amp_ids_sum(const ggml_cuda_amp_ids_args a) {
    constexpr int WARPS = AMP_IDS_EXPERTS/64;
    __shared__ int          wc[WARPS];
    __shared__ amp_ids_sums wt[WARPS];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid/32;
    int c[2]; // rows of the expert; hist: rows of the same expert in the blocks before
    amp_ids_sums t[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int e = 2*tid + i;
        c[i] = 0;
        if (e < a.n_expert) {
            for (int b = 0; b < AMP_IDS_BLOCKS; ++b) {
                int * h = a.hist + b*a.n_expert + e;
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
                a.hist[b*a.n_expert + e] += sc;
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

static bool amp_ids_on(const int cc) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_IDS");
        return e && e[0] ? atoi(e) != 0 : !ggml_defaults_legacy();
    }();
    return on && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= 800 && cc < 890;
}

bool ggml_cuda_amp_ids(ggml_backend_cuda_context & ctx, const ggml_cuda_amp_ids_args & a) {
    const int64_t pairs = (int64_t) a.n_used*a.n_tok;
    if (!amp_ids_on(ggml_cuda_info().devices[ctx.device].cc) || a.n_expert > AMP_IDS_EXPERTS || pairs < 8192 || pairs > (1 << 22) || // fewer: one block is as fast
            *std::max_element(a.max_tiles, a.max_tiles + 3) > 65535) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    amp_ids_pairs<false><<<AMP_IDS_BLOCKS, AMP_IDS_THREADS, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    amp_ids_sum<<<1, AMP_IDS_EXPERTS/2, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    amp_ids_pairs<true><<<AMP_IDS_BLOCKS, AMP_IDS_THREADS, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_IDS] expert map of a prompt built by %d blocks (first: %d tokens, %d of %d experts); GGML_CUDA_AMP_IDS=0 turns it off\n",
                AMP_IDS_BLOCKS, a.n_tok, a.n_used, a.n_expert);
    }
    return true;
}
