#include "topk-bisect.cuh"
#include "topk-bisect.h"

#define TOPK_BISECT_BLOCK 512

// number of valid keys >= t over the whole block; every thread gets the same count
template <int PER, int BLOCK>
static __device__ __forceinline__ int topk_bisect_count(const uint64_t (&keys)[PER], const uint32_t valid, const uint64_t t, int * s_part) {
    int n = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        n += ((valid >> j) & 1) && keys[j] >= t ? 1 : 0;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        n += __shfl_xor_sync(0xffffffff, n, off);
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) {
        s_part[threadIdx.x >> 5] = n;
    }
    __syncthreads();
    int total = 0;
#pragma unroll
    for (int w = 0; w < BLOCK/32; ++w) {
        total += s_part[w];
    }
    return total;
}

// the k largest valid keys, unordered, into out (k <= number of valid keys)
template <int PER, int BLOCK>
static __device__ __forceinline__ void topk_bisect_select(const uint64_t (&keys)[PER], const uint32_t valid, const int k,
        uint64_t * out, int * s_part, int * s_n) {
    const uint64_t t = ggml_topk_bisect_threshold([&](const uint64_t c) {
        return topk_bisect_count<PER, BLOCK>(keys, valid, c, s_part);
    }, k);
    if (threadIdx.x == 0) {
        *s_n = 0;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        if (((valid >> j) & 1) && keys[j] >= t) {
            out[atomicAdd(s_n, 1)] = keys[j];
        }
    }
    __syncthreads();
}

template <int BLOCK>
static __global__ void __launch_bounds__(BLOCK) topk_bisect_tile(const float * __restrict__ src, uint64_t * __restrict__ cand,
        const int ncols, const int ntiles, const int k) {
    constexpr int PER = GGML_TOPK_BISECT_TILE / BLOCK;
    static_assert(PER <= 32, "validity mask is 32 bits");
    __shared__ int s_part[BLOCK/32];
    __shared__ int s_n;
    const int     tile   = blockIdx.x;
    const int     row    = blockIdx.y;
    const int     c0     = tile * GGML_TOPK_BISECT_TILE;
    const int     nvalid = min(GGML_TOPK_BISECT_TILE, ncols - c0);
    const float * r      = src + (size_t) row * ncols;
    uint64_t keys[PER];
    uint32_t valid = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int i = j*BLOCK + threadIdx.x;
        keys[j] = i < nvalid ? ggml_topk_bisect_key(r[c0 + i], c0 + i, ncols) : 0;
        valid  |= i < nvalid ? 1u << j : 0u;
    }
    topk_bisect_select<PER, BLOCK>(keys, valid, min(k, nvalid), cand + ((size_t) row * ntiles + tile) * k, s_part, &s_n);
}

template <int BLOCK>
static __global__ void __launch_bounds__(BLOCK) topk_bisect_merge(const uint64_t * __restrict__ cand, int * __restrict__ dst,
        const int ncols, const int ntiles, const int k) {
    constexpr int PER = GGML_TOPK_BISECT_NCAND / BLOCK;
    constexpr int KP  = GGML_TOPK_BISECT_KMAX;
    static_assert(PER <= 32, "validity mask is 32 bits");
    __shared__ int      s_part[BLOCK/32];
    __shared__ int      s_n;
    __shared__ uint64_t s[KP];
    const int        row   = blockIdx.x;
    const int        ncand = ntiles * k;
    const uint64_t * c     = cand + (size_t) row * ncand;
    for (int i = threadIdx.x; i < KP; i += BLOCK) {
        s[i] = 0;
    }
    // a tile shorter than k (only the last one) wrote fewer than k slots; the rest are invalid
    uint64_t keys[PER];
    uint32_t valid = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int  i    = j*BLOCK + threadIdx.x;
        const int  tile = i / k;
        const bool ok   = i < ncand && i - tile*k < ncols - tile*GGML_TOPK_BISECT_TILE;
        keys[j] = ok ? c[i] : 0;
        valid  |= ok ? 1u << j : 0u;
    }
    topk_bisect_select<PER, BLOCK>(keys, valid, k, s, s_part, &s_n);
    // descending bitonic sort of the KP slots (k used, the rest 0)
    for (int size = 2; size <= KP; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
            for (int u = threadIdx.x; u < KP/2; u += BLOCK) {
                const int i = 2*u - (u & (stride - 1));
                const int j = i + stride;
                const uint64_t a = s[i];
                const uint64_t b = s[j];
                if ((a < b) == ((i & size) == 0)) {
                    s[i] = b;
                    s[j] = a;
                }
            }
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < k; i += BLOCK) {
        dst[(size_t) row * k + i] = ncols - 1 - (int) (uint32_t) s[i];
    }
}

int ggml_cuda_topk_bisect_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_TOPK_BISECT");
        return e != nullptr ? atoi(e) : 0;
    }();
    return mode;
}

bool ggml_cuda_topk_bisect_try(ggml_cuda_pool & pool, const float * src, int * dst, const int64_t ncols, const int64_t nrows,
        const int64_t k, cudaStream_t stream) {
    const int mode = ggml_cuda_topk_bisect_mode();
    if (mode <= 0 || !ggml_topk_bisect_fits(ncols, nrows, k) || (mode == 1 && k <= 64)) {
        return false;
    }
    const int ntiles = (int) ((ncols + GGML_TOPK_BISECT_TILE - 1) / GGML_TOPK_BISECT_TILE);
    ggml_cuda_pool_alloc<uint64_t> cand(pool, (size_t) nrows * ntiles * k);
    topk_bisect_tile<TOPK_BISECT_BLOCK><<<dim3(ntiles, nrows), TOPK_BISECT_BLOCK, 0, stream>>>(
            src, cand.get(), (int) ncols, ntiles, (int) k);
    topk_bisect_merge<TOPK_BISECT_BLOCK><<<(int) nrows, TOPK_BISECT_BLOCK, 0, stream>>>(
            cand.get(), dst, (int) ncols, ntiles, (int) k);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
