#pragma once
// [FTK] Exact top-k of wide f32 rows (logit rows of 64K..262K vocabularies), k <= 128, in two launches:
//   1. ftk_tile: grid (tiles, rows). A block holds one tile of FTK_TILE columns in registers (FTK_PER values per thread)
//      and writes the tile's k best keys in descending order.
//   2. ftk_merge: one block per row reads the tiles' lists and writes the row's k best column ids in descending order.
// Order: the 64-bit key below. A larger value ranks first; equal values rank the lower column first; -0 ranks as +0;
// NaN (either sign) ranks below -inf. Keys are unique, so the result is one well-defined list: the k first entries of
// a stable descending sort of the row (NaN last). This is the order the split path in top-k.cu returns.
//
// Select step (both kernels). Every thread holds n keys. Let T be the k-th largest of the per-thread maxima. k distinct
// threads hold a key >= T, so the k best keys of the block are all >= T, and only threads whose own maximum is >= T
// (exactly k of them) can hold such keys. The keys >= T (between k and k*n of them) are gathered into shared memory and
// ranked exactly: by counting larger keys when there are few, by a bitonic sort otherwise. No sampling, no estimate:
// the threshold only shrinks the set that is ranked.
//
// Self-contained (CUDA runtime only) so a standalone harness can include it.

#include <cstdint>
#include <cuda_runtime.h>

#define FTK_BLOCK     256
#define FTK_PER       32                        // values per thread in a tile
#define FTK_TILE      (FTK_BLOCK * FTK_PER)     // 8192 columns per tile
#define FTK_KMAX      128
#define FTK_MERGE_PER 16                        // candidate keys per thread in the merge: tiles*k <= 4096
#define FTK_GATHER    (FTK_KMAX * FTK_PER)      // worst case of the gather: k threads x FTK_PER keys each
#define FTK_RANK_MAX  512                       // gathered sets up to this size are ranked by counting

static __device__ __forceinline__ uint64_t ftk_key(const float v, const int col, const int ncols) {
    uint32_t b = __float_as_uint(v);
    b = b == 0x80000000u ? 0u : b;                       // -0 as +0
    b = (b & 0x80000000u) ? ~b : (b | 0x80000000u);      // order-preserving map to unsigned
    b = v != v ? 1u : b;                                 // NaN below -inf (-inf maps to 0x007fffff)
    return ((uint64_t) b << 32) | (uint32_t) (ncols - 1 - col);
}

// sum of v over the block; every thread gets the total. s_red: FTK_BLOCK/32 ints.
static __device__ __forceinline__ int ftk_block_sum(int v, int * s_red) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) {
        s_red[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    int t = 0;
#pragma unroll
    for (int w = 0; w < FTK_BLOCK/32; ++w) {
        t += s_red[w];
    }
    return t;
}

// Shared scratch of one select step.
struct ftk_smem {
    uint64_t gather[FTK_GATHER];   // gathered keys >= T (also the bitonic buffer)
    uint64_t tmax[FTK_BLOCK];      // per-thread maxima
    uint64_t thr;
    int      n_gather;
    int      red[FTK_BLOCK/32];
};

// The kk (1 <= kk <= number of keys > 0 held by the block) largest keys of the block, descending, into out[0..kk).
// keys[i] == 0 marks an empty slot (every real key is > 0). out may be global or shared memory.
template <int N>
static __device__ __forceinline__ void ftk_select(const uint64_t (&keys)[N], const int kk, ftk_smem & sm, uint64_t * out) {
    const int tid = threadIdx.x;

    uint64_t mx = 0;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        mx = keys[i] > mx ? keys[i] : mx;
    }
    sm.tmax[tid] = mx;
    if (tid == 0) {
        sm.n_gather = 0;
        sm.thr      = 1; // take every real key unless fewer than kk threads have one
    }
    __syncthreads();

    // rank of this thread's maximum among the maxima (maxima are unique unless 0)
    if (mx != 0) {
        int rank = 0;
#pragma unroll 8
        for (int j = 0; j < FTK_BLOCK; ++j) {
            rank += sm.tmax[j] > mx ? 1 : 0;
        }
        if (rank == kk - 1) {
            sm.thr = mx;
        }
    }
    __syncthreads();
    const uint64_t thr = sm.thr;

    // gather keys >= thr: one shared atomic per warp
    int mine = 0;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        mine += keys[i] >= thr ? 1 : 0;
    }
    const int lane = tid & 31;
    int incl = mine;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, incl, off);
        incl += lane >= off ? y : 0;
    }
    int base = 0;
    if (lane == 31) {
        base = atomicAdd(&sm.n_gather, incl);
    }
    base = __shfl_sync(0xffffffffu, base, 31) + incl - mine;
#pragma unroll
    for (int i = 0; i < N; ++i) {
        if (keys[i] >= thr) {
            sm.gather[base++] = keys[i];
        }
    }
    __syncthreads();
    const int ng = sm.n_gather;

    if (ng <= FTK_RANK_MAX) {
        // rank by counting: the gathered keys are unique, so ranks 0..ng-1 are a permutation
        for (int i = tid; i < ng; i += FTK_BLOCK) {
            const uint64_t a = sm.gather[i];
            int rank = 0;
            for (int j = 0; j < ng; ++j) {
                rank += sm.gather[j] > a ? 1 : 0;
            }
            if (rank < kk) {
                out[rank] = a;
            }
        }
    } else {
        // descending bitonic sort of the next power of two (<= FTK_GATHER), padded with 0
        int np = 1;
        while (np < ng) {
            np <<= 1;
        }
        for (int i = ng + tid; i < np; i += FTK_BLOCK) {
            sm.gather[i] = 0;
        }
        for (int size = 2; size <= np; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                __syncthreads();
                for (int t = tid; t < np/2; t += FTK_BLOCK) {
                    const int i = 2*t - (t & (stride - 1));
                    const int j = i + stride;
                    const uint64_t a = sm.gather[i];
                    const uint64_t b = sm.gather[j];
                    if ((a < b) == ((i & size) == 0)) {
                        sm.gather[i] = b;
                        sm.gather[j] = a;
                    }
                }
            }
        }
        __syncthreads();
        for (int i = tid; i < kk; i += FTK_BLOCK) {
            out[i] = sm.gather[i];
        }
    }
    __syncthreads();
}

// cand: [rows][tiles][k] keys, each tile's list descending, 0-padded past min(k, valid columns of the tile)
static __global__ void __launch_bounds__(FTK_BLOCK) ftk_tile(const float * __restrict__ src, uint64_t * __restrict__ cand,
        const int ncols, const int ntiles, const int k) {
    __shared__ ftk_smem sm;
    const int tile   = blockIdx.x;
    const int row    = blockIdx.y;
    const int c0     = tile * FTK_TILE;
    const int nvalid = min(FTK_TILE, ncols - c0);
    const float * r  = src + (size_t) row * ncols + c0;

    uint64_t keys[FTK_PER];
    // 16-byte loads when the tile start is 16-byte aligned and the tile is whole; column of value (j, e) = (j*BLOCK + tid)*4 + e
    const bool vec = nvalid == FTK_TILE && ((reinterpret_cast<uintptr_t>(r) & 15) == 0);
    if (vec) {
        const float4 * r4 = reinterpret_cast<const float4 *>(r);
#pragma unroll
        for (int j = 0; j < FTK_PER/4; ++j) {
            const int    c4 = j*FTK_BLOCK + threadIdx.x;
            const float4 v  = __ldg(r4 + c4);
            keys[4*j + 0] = ftk_key(v.x, c0 + 4*c4 + 0, ncols);
            keys[4*j + 1] = ftk_key(v.y, c0 + 4*c4 + 1, ncols);
            keys[4*j + 2] = ftk_key(v.z, c0 + 4*c4 + 2, ncols);
            keys[4*j + 3] = ftk_key(v.w, c0 + 4*c4 + 3, ncols);
        }
    } else {
#pragma unroll
        for (int j = 0; j < FTK_PER; ++j) {
            const int i = j*FTK_BLOCK + threadIdx.x;
            keys[j] = i < nvalid ? ftk_key(__ldg(r + i), c0 + i, ncols) : 0;
        }
    }
    const int kk  = min(k, nvalid);
    uint64_t * out = cand + ((size_t) row * ntiles + tile) * k;
    ftk_select<FTK_PER>(keys, kk, sm, out);
    for (int i = kk + threadIdx.x; i < k; i += FTK_BLOCK) {
        out[i] = 0;
    }
}

// dst: [rows][k] column ids, descending key order. vals (optional): the matching logits.
static __global__ void __launch_bounds__(FTK_BLOCK) ftk_merge(const float * __restrict__ src, const uint64_t * __restrict__ cand,
        int * __restrict__ dst, float * __restrict__ vals, const int ncols, const int ntiles, const int k) {
    __shared__ ftk_smem sm;
    __shared__ uint64_t best[FTK_KMAX];
    const int row   = blockIdx.x;
    const int ncand = ntiles * k;
    const uint64_t * c = cand + (size_t) row * ncand;

    uint64_t keys[FTK_MERGE_PER];
#pragma unroll
    for (int j = 0; j < FTK_MERGE_PER; ++j) {
        const int i = j*FTK_BLOCK + threadIdx.x;
        keys[j] = i < ncand ? c[i] : 0;
    }
    const int kk = min(k, ncols);
    ftk_select<FTK_MERGE_PER>(keys, kk, sm, best);
    for (int i = threadIdx.x; i < kk; i += FTK_BLOCK) {
        const int col = ncols - 1 - (int) (uint32_t) best[i];
        dst[(size_t) row * k + i] = col;
        if (vals) {
            vals[(size_t) row * k + i] = src[(size_t) row * ncols + col];
        }
    }
}

static __host__ __forceinline__ bool ftk_fits(const int64_t ncols, const int64_t nrows, const int64_t k) {
    const int64_t ntiles = (ncols + FTK_TILE - 1) / FTK_TILE;
    return ncols >= 2*FTK_TILE && ncols <= (int64_t) 0x7fffffff && k >= 1 && k <= FTK_KMAX &&
           ntiles * k <= (int64_t) FTK_MERGE_PER * FTK_BLOCK && nrows >= 1 && nrows <= 65535;
}

static __host__ __forceinline__ int ftk_ntiles(const int64_t ncols) {
    return (int) ((ncols + FTK_TILE - 1) / FTK_TILE);
}

// cand must hold nrows * ntiles * k keys
static __host__ __forceinline__ void ftk_launch(const float * src, uint64_t * cand, int * dst, float * vals,
        const int ncols, const int nrows, const int k, cudaStream_t stream) {
    const int ntiles = ftk_ntiles(ncols);
    ftk_tile<<<dim3(ntiles, nrows), FTK_BLOCK, 0, stream>>>(src, cand, ncols, ntiles, k);
    ftk_merge<<<nrows, FTK_BLOCK, 0, stream>>>(src, cand, dst, vals, ncols, ntiles, k);
}
